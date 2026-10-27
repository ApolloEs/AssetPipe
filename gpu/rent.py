"""Rent, prepare and release the GPU host by hand. Runs on this machine.

The gpu-manager service rents on demand (decision 0007); this is the manual
command line over the same code (src/assetpipe/gpuhost), for when it is not
running. If it is, it adopts what `up` rents: holds its tunnel, releases it
when idle.

    uv run python gpu/rent.py offers            the best suitable machines (free)
    uv run python gpu/rent.py up --offer ID [ID ...]   rent the first that starts, install, start the server
    uv run python gpu/rent.py wait              until the server is ready
    uv run python gpu/rent.py status            instance, setup progress, server health
    uv run python gpu/rent.py down              destroy it, and confirm nothing is billing
    uv run python gpu/rent.py build-image --repo USER/assetpipe-gpu [--push]

With GPU_IMAGE set in .env, `up` starts from that prebuilt image (gpu/Dockerfile)
and only downloads the weights; without it, or with --from-scratch, it installs
everything on the stock PyTorch image, as gpu/setup.sh does.

vast.ai is called through its REST API with VAST_API_KEY from .env. The only
secret sent to the rented machine is the Hugging Face token, read from .env and
checked here first, so a bad token never costs GPU time.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from assetpipe.gpuhost import host as hosts
from assetpipe.gpuhost.offers import DISK_GB, OFFER_QUERY, describe, rank
from assetpipe.gpuhost.tokens import CheckFailed, check_token
from assetpipe.gpuhost.vast import (
    HttpsTransport,
    OfferGone,
    Vast,
    VastError,
    create_payload,
)

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".gpu"
INSTANCE_FILE = STATE / "instance.json"
SSH_KEY = Path.home() / ".ssh" / "vast_ed25519"
run = hosts.run


def env_value(name: str, env_file: Path = ROOT / ".env") -> str | None:
    """A setting from .env, unquoted; None when absent or empty."""
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{name}="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if value:
                return value
    return None


def hf_token(env_file: Path = ROOT / ".env") -> str:
    token = env_value("HF_TOKEN", env_file)
    if not token:
        raise SystemExit("HF_TOKEN is not set in .env")
    return token


def vast_client() -> Vast:
    key = env_value("VAST_API_KEY")
    if not key:
        raise SystemExit("VAST_API_KEY is not set in .env (vast.ai: Account, API keys)")
    return Vast(HttpsTransport(key))


def access() -> hosts.Access:
    key = Path(env_value("VAST_SSH_KEY") or SSH_KEY)
    return hosts.Access(key=key, state_dir=STATE, gpu_dir=ROOT / "gpu")


def wait_running(vast: Vast, instance_id: int, poll: float = 10.0, timeout: float = 1800.0) -> dict:
    """Until the instance runs. One queued instead of started, or too slow, is destroyed.

    A host without the image cached downloads it first ("loading").
    """
    deadline = time.monotonic() + timeout
    last_message = None
    while time.monotonic() < deadline:
        instance = vast.instance(instance_id) or {}
        if instance.get("actual_status") == "running":
            return instance
        message = f"{instance.get('actual_status')}: {instance.get('status_msg') or ''}".strip()
        if message != last_message:
            print(f"{time.strftime('%H:%M:%S')}  instance {instance_id} {message[:160]}", flush=True)
            last_message = message
        if instance.get("intended_status") == "stopped":
            vast.destroy(instance_id)
            raise OfferGone(f"instance {instance_id} was queued instead of started "
                            f"({instance.get('status_msg')}); destroyed")
        time.sleep(poll)
    vast.destroy(instance_id)
    raise OfferGone(f"instance {instance_id} did not start within {timeout:.0f}s; destroyed")


def reachable(addresses: list[tuple[str, int]], tries: int = 30, pause: float = 10.0) -> tuple[str, int]:
    """The first address that answers SSH, within about five minutes."""
    for _ in range(tries):
        for host, port in addresses:
            if hosts.answers(access(), host, port, run):
                return host, port
        time.sleep(pause)
    raise SystemExit(f"could not reach the instance over SSH at any of {addresses}")


def remote_health(host: str, port: int) -> dict | None:
    reply = run(access().ssh(host, port, "curl -s -m 5 http://127.0.0.1:8100/health"), check=False)
    try:
        return json.loads(reply.stdout) if reply.stdout else None
    except ValueError:
        return None


def load_instance() -> dict:
    if not INSTANCE_FILE.is_file():
        raise SystemExit("no rented instance on record (.gpu/instance.json): run `up` first")
    return json.loads(INSTANCE_FILE.read_text(encoding="utf-8"))


def save_instance(record: dict) -> None:
    INSTANCE_FILE.write_text(json.dumps(record, indent=2), encoding="utf-8")


# --- commands ------------------------------------------------------------------------------


def cmd_offers(args: argparse.Namespace) -> None:
    rows = rank(vast_client().search_offers(OFFER_QUERY, storage_gb=DISK_GB))[:6]
    if not rows:
        print("no suitable offers right now")
    for row in rows:
        print(describe(row))


def cmd_up(args: argparse.Namespace) -> None:
    if INSTANCE_FILE.is_file():
        raise SystemExit(f"an instance is already on record: {load_instance()['id']} (run `down` first)")
    image = None if args.from_scratch else env_value("GPU_IMAGE")
    try:
        print(f"Hugging Face token OK for {check_token(hf_token())}")
    except CheckFailed as exc:
        raise SystemExit(str(exc)) from None
    print(f"starting from {image or hosts.BASE_IMAGE + ' (full setup)'}")
    STATE.mkdir(exist_ok=True)
    vast = vast_client()
    payload = create_payload(image or hosts.BASE_IMAGE, disk_gb=DISK_GB, onstart=hosts.ONSTART)
    for offer_id in args.offer:
        try:
            instance_id = vast.create(offer_id, payload)
        except OfferGone as exc:
            print(exc, flush=True)
            continue
        # On record before anything else can fail, so `down` can always destroy it
        record = {"id": instance_id, "host": None, "port": None, "gpu": None, "dph_total": None,
                  "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        save_instance(record)
        try:
            instance = wait_running(vast, instance_id)
        except OfferGone as exc:
            print(exc, flush=True)
            INSTANCE_FILE.unlink()
            continue
        break
    else:
        raise SystemExit("none of the offers could start; list them again with `offers`")
    record.update(gpu=instance.get("gpu_name"), dph_total=instance.get("dph_total"))
    save_instance(record)
    host, port = reachable(hosts.ssh_addresses(instance))
    record.update(host=host, port=port)
    save_instance(record)
    print(f"instance {record['id']} running ({record['gpu']}, ${float(record['dph_total'] or 0):.3f}/h), SSH {host}:{port}")
    hosts.prepare(access(), host, port, hf_token(), "weights" if image else "all", run)
    print(f"{'weights' if image else 'setup'} and server started in tmux; `wait` follows them "
          f"({'about 8-10 min' if image else 'about 12-25 min'})")


def image_tag(repo: str) -> str:
    """The repository at this commit: the image is named by the code it was built from."""
    commit = run(["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"]).stdout.decode().strip()
    dirty = run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "gpu"]).stdout.strip()
    if dirty:
        raise SystemExit("gpu/ has uncommitted changes: commit them, so the tag names what is in the image")
    return f"{repo}:{commit}"


def cmd_build_image(args: argparse.Namespace) -> None:
    tag = image_tag(args.repo)
    # Streamed, not captured: a first build compiles for half an hour or more
    subprocess.run(["docker", "build", "-f", str(ROOT / "gpu" / "Dockerfile"), "-t", tag,
                    str(ROOT / "gpu")], check=True)
    print(f"built {tag}")
    if args.push:
        # docker push uploads the 7 GB PyTorch base as if it were new. Copying it
        # into the repository first happens on Docker Hub's side in seconds, so
        # the push finds those layers there and uploads only ours
        subprocess.run(["docker", "buildx", "imagetools", "create", "-t",
                        f"{args.repo}:pytorch-base", hosts.BASE_IMAGE], check=True)
        subprocess.run(["docker", "push", tag], check=True)
        print(f"pushed {tag}; set GPU_IMAGE={tag} in .env")


def cmd_status(args: argparse.Namespace) -> None:
    record = load_instance()
    instance = vast_client().instance(int(record["id"])) or {}
    state = instance.get("actual_status", "not listed")
    print(f"instance {record['id']} ({record['gpu']}): {state}, since {record['started']}")
    if state == "running" and record.get("host"):
        setup = hosts.setup_log(access(), record["host"], record["port"], run)
        if setup:
            print(setup)
        server = remote_health(record["host"], record["port"])
        print(f"server: {'ready' if server and server.get('ready') else (server or {}).get('detail', 'not answering')}")


def cmd_wait(args: argparse.Namespace) -> None:
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        record = load_instance()
        server = remote_health(record["host"], record["port"]) or {}
        if server.get("ready"):
            print(f"server ready: {server.get('gpu')}, versions {server.get('versions')}")
            return
        setup = hosts.setup_log(access(), record["host"], record["port"], run)
        if "GPU_EXIT" in setup:
            print(setup)
            raise SystemExit("setup or the server stopped: see /root/setup.log and /root/server.log")
        last = setup.splitlines()[-1:] or ["starting"]
        print(f"{time.strftime('%H:%M:%S')}  {last[0]}  | server: {server.get('detail', 'not up yet')}", flush=True)
        time.sleep(args.poll)
    raise SystemExit(f"not ready after {args.timeout:.0f}s")


def cmd_down(args: argparse.Namespace) -> None:
    record = load_instance()
    vast = vast_client()
    try:
        vast.destroy(int(record["id"]))
    except VastError as exc:
        print(f"destroy: {exc}")
    for _ in range(12):
        if int(record["id"]) not in {int(i["id"]) for i in vast.instances()}:
            break
        time.sleep(5)
    left = vast.instances()
    INSTANCE_FILE.unlink()
    if left:
        print(f"instance {record['id']} destroyed, but the account still lists: {[i['id'] for i in left]}")
    else:
        print(f"instance {record['id']} destroyed; nothing is billing")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("offers").set_defaults(func=cmd_offers)
    up = sub.add_parser("up")
    up.add_argument("--offer", type=int, nargs="+", required=True, help="tried in this order")
    up.add_argument("--from-scratch", action="store_true", help="ignore GPU_IMAGE: install on the stock image")
    up.set_defaults(func=cmd_up)
    build = sub.add_parser("build-image")
    build.add_argument("--repo", required=True, help="Docker Hub repository, e.g. someone/assetpipe-gpu")
    build.add_argument("--push", action="store_true", help="push after building (needs `docker login`)")
    build.set_defaults(func=cmd_build_image)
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
