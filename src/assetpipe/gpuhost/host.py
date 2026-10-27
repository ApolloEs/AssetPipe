"""The rented machine, over SSH: reach it, upload gpu/, start setup and the server, tunnel to it.

The GPU server listens on the machine's own loopback only (gpu/server.py), so
the only way in is SSH with our key. The Tunnel forwards 0.0.0.0:8100 here to
it; the gpu-worker reaches the server at gpu-manager:8100 through it.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

BASE_IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
# What prepare() copies to /root/gpu on the host: setup.sh installs o-voxel with
# the rasterizer and its patch; compare_uvraster.py checks it against nvdiffrast
UPLOADS = ("setup.sh", "server.py", "uvraster.py", "o-voxel-uvraster.patch", "compare_uvraster.py")
ONSTART = "touch /root/.no_auto_tmux"  # vast.ai's own tmux would hold the session we start
SERVER_PORT = 8100
CRLF, LF = bytes([13, 10]), bytes([10])

Runner = Callable[..., subprocess.CompletedProcess]


def run(cmd: Sequence[str], *, input: bytes | None = None, check: bool = True,
        timeout: float | None = 120) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), input=input, capture_output=True, check=check, timeout=timeout)


@dataclass(frozen=True)
class Access:
    """How to reach rented machines: our key, our known_hosts, and the gpu/ folder to upload."""

    key: Path
    state_dir: Path  # known_hosts and the LF copies of the uploads
    gpu_dir: Path

    @property
    def known_hosts(self) -> Path:
        return self.state_dir / "known_hosts"

    def ssh_options(self, port: int, *, flag: str = "-p") -> list[str]:
        return [
            "-i", str(self.key), flag, str(port),
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={self.known_hosts}",
            "-o", "ConnectTimeout=20", "-o", "LogLevel=ERROR", "-o", "BatchMode=yes",
        ]

    def ssh(self, host: str, port: int, *remote: str) -> list[str]:
        return ["ssh", *self.ssh_options(port), f"root@{host}", *remote]


def usable_key(key: Path, into: Path) -> Path:
    """The key with mode 600. A key mounted from Windows reads as open to all,
    and ssh refuses such a key; a private copy is what it accepts."""
    try:
        if key.stat().st_mode & 0o077 == 0 or os.name == "nt":
            return key
    except OSError:
        return key
    into.mkdir(parents=True, exist_ok=True)
    copy = into / "ssh_key"
    shutil.copyfile(key, copy)
    copy.chmod(0o600)
    return copy


def ssh_addresses(instance: dict) -> list[tuple[str, int]]:
    """The direct address first (faster) when the host has one, then vast.ai's
    proxy: some hosts' firewalls drop the direct port."""
    addresses = []
    ports = (instance.get("ports") or {}).get("22/tcp") or []
    if instance.get("public_ipaddr") and ports:
        addresses.append((instance["public_ipaddr"], int(ports[0]["HostPort"])))
    if instance.get("ssh_host") and instance.get("ssh_port"):
        addresses.append((instance["ssh_host"], int(instance["ssh_port"])))
    return addresses


def answers(access: Access, host: str, port: int, runner: Runner = run) -> bool:
    """One try: does sshd let us in? A host can report `running` while it still
    unpacks the image, and sshd answer minutes later (twice on 25 Oct)."""
    try:
        return runner(access.ssh(host, port, "true"), check=False, timeout=40).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def start_command(phase: str) -> str:
    """Setup's phase in tmux, then the server: `all` on the stock image,
    `weights` on the prebuilt one, which has everything else."""
    return (
        "tmux new-session -d -s gpu "
        f"'bash /root/gpu/setup.sh {phase} > /root/setup.log 2>&1 && cd /root/TRELLIS.2 && "
        "PYTHONPATH=/root/TRELLIS.2 python /root/gpu/server.py --trellis /root/TRELLIS.2 "
        "> /root/server.log 2>&1; echo GPU_EXIT=$? >> /root/setup.log'"
    )


def prepare(access: Access, host: str, port: int, token: str, phase: str = "weights",
            runner: Runner = run) -> None:
    """Copy the Hugging Face token and gpu/ up, then start setup and the server in tmux.

    UPLOADS go up even onto the prebuilt image: they change more often than
    the environment does. The token is written through stdin with umask 077,
    so it never appears in a command line or a log.
    """
    runner(access.ssh(host, port, "mkdir -p /root/gpu /root/.cache/huggingface"))
    runner(access.ssh(host, port, "umask 077; cat > /root/.cache/huggingface/token"), input=token.encode())
    # Uploaded with LF line endings whatever the checkout has: bash on the host
    # reads a CRLF script's `set -o pipefail` as an unknown option
    upload = access.state_dir / "upload"
    upload.mkdir(parents=True, exist_ok=True)
    for name in UPLOADS:
        (upload / name).write_bytes((access.gpu_dir / name).read_bytes().replace(CRLF, LF))
    runner(["scp", *access.ssh_options(port, flag="-P"),
            *(str(upload / name) for name in UPLOADS), f"root@{host}:/root/gpu/"])
    runner(access.ssh(host, port, start_command(phase)))


def setup_log(access: Access, host: str, port: int, runner: Runner = run) -> str:
    """setup.log's milestones, for the dashboard's boot detail and `rent.py status`."""
    try:
        reply = runner(access.ssh(host, port, "grep -E '^(===|commit|weights|IMPORTS|GPU_EXIT)' "
                                              "/root/setup.log | tail -15"), check=False, timeout=40)
    except subprocess.TimeoutExpired:
        return ""
    return reply.stdout.decode("utf-8", "replace").strip()


class Tunnel:
    """ssh -N -L 0.0.0.0:8100:127.0.0.1:8100, kept up: restarted 5 s after it exits.

    Keepalives (15 s, 3 missed) notice a dead link within a minute;
    ExitOnForwardFailure makes a tunnel that cannot listen exit instead of
    pretending. Readiness is never judged by this process: the manager asks
    the GPU server's /health through it.
    """

    def __init__(self, access: Access, host: str, port: int, *, listen: str = "0.0.0.0",
                 popen: Callable[..., subprocess.Popen] = subprocess.Popen) -> None:
        self.access, self.host, self.port, self.listen = access, host, port, listen
        self._popen = popen
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread = threading.Thread(target=self._run, name="tunnel", daemon=True)
        self.restarts = 0

    def start(self) -> Tunnel:
        self._thread.start()
        return self

    def _command(self) -> list[str]:
        return [
            "ssh", "-N", *self.access.ssh_options(self.port),
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-o", "ExitOnForwardFailure=yes",
            "-L", f"{self.listen}:{SERVER_PORT}:127.0.0.1:{SERVER_PORT}", f"root@{self.host}",
        ]

    def _run(self) -> None:
        while not self._stop.is_set():
            self._proc = self._popen(self._command(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            _, err = self._proc.communicate()
            if self._stop.is_set():
                return
            self.restarts += 1
            log.warning("tunnel to %s:%s closed (%s); reconnecting in 5 s",
                        self.host, self.port, (err or b"").decode("utf-8", "replace").strip()[:200] or "no message")
            self._stop.wait(5)

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()


def scratch_dir() -> Path:
    return Path(tempfile.gettempdir()) / "assetpipe-gpu"
