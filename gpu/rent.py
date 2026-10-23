"""Rent, prepare and release the GPU host. Runs on this machine; drives the vastai CLI.

    uv run python gpu/rent.py offers            the cheapest suitable machines (free)
    uv run python gpu/rent.py up --offer ID     rent one, install, start the server (billing starts)
    uv run python gpu/rent.py wait              until the server is ready (setup takes ~20-25 min)
    uv run python gpu/rent.py status            instance, setup progress, server health
    uv run python gpu/rent.py down              destroy it, and confirm nothing is billing

What `up` writes to .gpu/ (git-ignored) is what the gpu-tunnel compose
service reads: the instance's SSH address and a copy of the SSH key.

The only secret sent to the rented machine is the Hugging Face token, read
from .env and checked here first, so a bad token never costs GPU time.
"""

from __future__ import annotations

import argparse
import json
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".gpu"
INSTANCE_FILE = STATE / "instance.json"
SSH_KEY = Path.home() / ".ssh" / "vast_ed25519"
IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
DISK_GB = 120
LABEL = "assetpipe-gpu"
GATED_MODEL = "facebook/dinov3-vitl16-pretrain-lvd1689m"

# 24 GB or more, one GPU, on demand from a reliable host. Host RAM: FLUX.2
# waits in CPU memory while TRELLIS.2 works (gpu/server.py).
OFFER_QUERY = (
    "gpu_ram>=23 num_gpus=1 rentable=true verified=true reliability>0.98 cuda_vers>=12.4 "
    f"direct_port_count>=1 inet_down>=300 disk_space>={DISK_GB} cpu_ram>=48"
)
# Ampere and Ada only (compute capability 8.x): TRELLIS.2's pinned stack does
# not build for Blackwell (decision 0002)
ARCH_RANGE = (800, 900)

Runner = Callable[[Sequence[str]], subprocess.CompletedProcess]


def run(cmd: Sequence[str], *, input: bytes | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), input=input, capture_output=True, check=check)


def vast(runner: Runner, *args: str) -> Any:
    proc = runner(["vastai", *args, "--raw"])
    text = proc.stdout.decode("utf-8", "replace").strip()
    try:
        return json.loads(text) if text else None
    except ValueError:
        raise SystemExit(f"vastai {' '.join(args)} did not answer JSON: {text[:200]}") from None


# --- offers ----------------------------------------------------------------------------


def suitable(offers: list[dict]) -> list[dict]:
    """Cheapest first, Ampere and Ada only."""
    low, high = ARCH_RANGE
    kept = [o for o in offers if low <= int(o.get("compute_cap") or 0) < high]
    return sorted(kept, key=lambda o: o["dph_total"])


def describe(offer: dict) -> str:
    download = (offer.get("inet_down_cost") or 0) * 40
    return (
        f"{offer['id']:>9}  {offer['gpu_name']:<10} ${offer['dph_total']:.3f}/h  "
        f"reliability {offer['reliability']:.3f}  RAM {offer['cpu_ram'] / 1024:.0f} GB  "
        f"{offer['cpu_cores_effective']:.0f} cores  down {offer['inet_down']:.0f} Mb/s "
        f"(~${download:.2f} for 40 GB)  {offer.get('geolocation') or '?'}"
    )


def offers(runner: Runner, limit: int = 6) -> list[dict]:
    rows = vast(runner, "search", "offers", OFFER_QUERY, "-d", "--storage", str(DISK_GB), "-o", "dph_total")
    return suitable(rows or [])[:limit]


# --- the instance ----------------------------------------------------------------------


class OfferGone(SystemExit):
    """The machine was rented by someone else first: pick another offer."""


def create(runner: Runner, offer_id: int, poll: float = 10.0, timeout: float = 600.0) -> dict:
    """Rent the offer and wait until it runs. A start that comes back queued
    means the GPU went to someone else: the empty instance is destroyed at once,
    since it would bill for disk while waiting for nothing."""
    reply = vast(
        runner, "create", "instance", str(offer_id), "--image", IMAGE, "--disk", str(DISK_GB),
        "--ssh", "--direct", "--label", LABEL, "--onstart-cmd", "touch /root/.no_auto_tmux",
    )
    instance_id = (reply or {}).get("new_contract")
    if not instance_id:
        raise SystemExit(f"vastai create failed: {reply}")
    if not reply.get("success"):
        destroy(runner, instance_id)
        raise OfferGone(f"offer {offer_id} was taken before it started; instance {instance_id} destroyed")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        instance = vast(runner, "show", "instance", str(instance_id)) or {}
        if instance.get("actual_status") == "running":
            return instance
        if instance.get("intended_status") == "stopped":
            destroy(runner, instance_id)
            raise OfferGone(f"offer {offer_id} was taken before it started; instance {instance_id} destroyed")
        time.sleep(poll)
    destroy(runner, instance_id)
    raise SystemExit(f"instance {instance_id} did not start within {timeout:.0f}s; destroyed")


def destroy(runner: Runner, instance_id: int) -> None:
    runner(["vastai", "destroy", "instance", str(instance_id), "-y"])


def billing(runner: Runner) -> list[dict]:
    """Every instance on the account: anything listed is still costing money."""
    return vast(runner, "show", "instances") or []


def ssh_address(instance: dict) -> tuple[str, int]:
    """The direct address when the host has one (faster), else vast.ai's proxy."""
    ports = (instance.get("ports") or {}).get("22/tcp") or []
    if instance.get("public_ipaddr") and ports:
        return instance["public_ipaddr"], int(ports[0]["HostPort"])
    return instance["ssh_host"], int(instance["ssh_port"])


# --- the Hugging Face token --------------------------------------------------------------


def hf_token(env_file: Path = ROOT / ".env") -> str:
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("HF_TOKEN="):
            token = line.split("=", 1)[1].strip().strip('"').strip("'")
            if token:
                return token
    raise SystemExit("HF_TOKEN is not set in .env")


def check_token(token: str, opener: Callable = urllib.request.urlopen) -> str:
    """The token's user name, if it is valid and can read the gated DINOv3 weights."""
    context = ssl.create_default_context()  # the system's certificates, like the browser

    def get(url: str) -> Any:
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with opener(request, timeout=20, context=context) as response:
            return json.loads(response.read() or b"{}")

    try:
        user = get("https://huggingface.co/api/whoami-v2")["name"]
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Hugging Face rejected HF_TOKEN ({exc.code}): check .env") from None
    try:
        get(f"https://huggingface.co/api/models/{GATED_MODEL}/auth-check")
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HF_TOKEN cannot read {GATED_MODEL} ({exc.code}): accept its licence on huggingface.co") from None
    return user


# --- the remote ----------------------------------------------------------------------------


def ssh_command(host: str, port: int, *remote: str) -> list[str]:
    return [
        "ssh", "-i", str(SSH_KEY), "-p", str(port),
        "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={STATE / 'known_hosts'}",
        "-o", "ConnectTimeout=20", "-o", "LogLevel=ERROR", f"root@{host}", *remote,
    ]


START = (
    "tmux new-session -d -s gpu "
    "'bash /root/gpu/setup.sh > /root/setup.log 2>&1 && cd /root/TRELLIS.2 && "
    "PYTHONPATH=/root/TRELLIS.2 python /root/gpu/server.py --trellis /root/TRELLIS.2 "
    "> /root/server.log 2>&1; echo GPU_EXIT=$? >> /root/setup.log'"
)


def prepare(host: str, port: int, token: str) -> None:
    """Copy the token and gpu/ up, then start setup and the server in tmux."""
    for attempt in range(10):  # sshd can take a moment after the instance reports running
        if run(ssh_command(host, port, "mkdir -p /root/gpu /root/.cache/huggingface"), check=False).returncode == 0:
            break
        time.sleep(10)
    else:
        raise SystemExit(f"could not reach the instance over SSH at {host}:{port}")
    run(ssh_command(host, port, "umask 077; cat > /root/.cache/huggingface/token"), input=token.encode())
    run([
        "scp", "-i", str(SSH_KEY), "-P", str(port), "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"UserKnownHostsFile={STATE / 'known_hosts'}", "-o", "LogLevel=ERROR",
        str(ROOT / "gpu" / "setup.sh"), str(ROOT / "gpu" / "server.py"), f"root@{host}:/root/gpu/",
    ])
    run(ssh_command(host, port, START))


def remote_status(host: str, port: int) -> dict[str, Any]:
    log = run(ssh_command(host, port, "grep -E '^(===|commit|weights|IMPORTS|GPU_EXIT)' /root/setup.log | tail -15"),
              check=False).stdout.decode("utf-8", "replace")
    health = run(ssh_command(host, port, "curl -s -m 5 http://127.0.0.1:8100/health"), check=False).stdout
    try:
        server = json.loads(health) if health else None
    except ValueError:
        server = None
    return {"setup": log.strip(), "server": server}


def load_instance() -> dict:
    if not INSTANCE_FILE.is_file():
        raise SystemExit("no rented instance on record (.gpu/instance.json): run `up` first")
    return json.loads(INSTANCE_FILE.read_text(encoding="utf-8"))


# --- commands ------------------------------------------------------------------------------


def cmd_offers(args: argparse.Namespace) -> None:
    rows = offers(run)
    if not rows:
        print("no suitable offers right now")
    for row in rows:
        print(describe(row))


def cmd_up(args: argparse.Namespace) -> None:
    if INSTANCE_FILE.is_file():
        raise SystemExit(f"an instance is already on record: {load_instance()['id']} (run `down` first)")
    print(f"Hugging Face token OK for {check_token(hf_token())}")
    STATE.mkdir(exist_ok=True)
    instance = create(run, args.offer)
    host, port = ssh_address(instance)
    record = {
        "id": instance["id"], "host": host, "port": port, "gpu": instance.get("gpu_name"),
        "dph_total": instance.get("dph_total"), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    INSTANCE_FILE.write_text(json.dumps(record, indent=2), encoding="utf-8")
    shutil.copyfile(SSH_KEY, STATE / "ssh_key")  # for the gpu-tunnel container
    print(f"instance {record['id']} running ({record['gpu']}, ${record['dph_total']:.3f}/h), SSH {host}:{port}")
    prepare(host, port, hf_token())
    print("setup and server started in tmux; `wait` follows them (about 20-25 min)")


def cmd_status(args: argparse.Namespace) -> dict:
    record = load_instance()
    listed = {i["id"]: i for i in billing(run)}
    state = listed.get(record["id"], {}).get("actual_status", "not listed")
    status = remote_status(record["host"], record["port"]) if state == "running" else {}
    print(f"instance {record['id']} ({record['gpu']}): {state}, since {record['started']}")
    if status.get("setup"):
        print(status["setup"])
    server = status.get("server")
    print(f"server: {'ready' if server and server.get('ready') else (server or {}).get('detail', 'not answering')}")
    return status


def cmd_wait(args: argparse.Namespace) -> None:
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        record = load_instance()
        status = remote_status(record["host"], record["port"])
        server = status.get("server") or {}
        if server.get("ready"):
            print(f"server ready: {server.get('gpu')}, versions {server.get('versions')}")
            return
        if "GPU_EXIT" in status.get("setup", ""):
            print(status["setup"])
            raise SystemExit("setup or the server stopped: see /root/setup.log and /root/server.log")
        last = (status.get("setup") or "").splitlines()[-1:] or ["starting"]
        print(f"{time.strftime('%H:%M:%S')}  {last[0]}  | server: {server.get('detail', 'not up yet')}", flush=True)
        time.sleep(args.poll)
    raise SystemExit(f"not ready after {args.timeout:.0f}s")


def cmd_down(args: argparse.Namespace) -> None:
    record = load_instance()
    destroy(run, record["id"])
    for _ in range(12):
        if record["id"] not in {i["id"] for i in billing(run)}:
            break
        time.sleep(5)
    left = billing(run)
    INSTANCE_FILE.unlink()
    (STATE / "ssh_key").unlink(missing_ok=True)
    if left:
        print(f"instance {record['id']} destroyed, but the account still lists: {[i['id'] for i in left]}")
    else:
        print(f"instance {record['id']} destroyed; nothing is billing")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("offers").set_defaults(func=cmd_offers)
    up = sub.add_parser("up")
    up.add_argument("--offer", type=int, required=True)
    up.set_defaults(func=cmd_up)
    sub.add_parser("status").set_defaults(func=cmd_status)
    wait = sub.add_parser("wait")
    wait.add_argument("--timeout", type=float, default=3600)
    wait.add_argument("--poll", type=float, default=60)
    wait.set_defaults(func=cmd_wait)
    sub.add_parser("down").set_defaults(func=cmd_down)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
