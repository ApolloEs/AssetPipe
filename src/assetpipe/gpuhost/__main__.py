"""Run the gpu-manager (the gpu-manager compose service, profile gpu).

    python -m assetpipe.gpuhost

Needs VAST_API_KEY, HF_TOKEN and the SSH key vast.ai knows (VAST_SSH_KEY);
GPU_IMAGE for a 13-minute boot. On SIGTERM (docker stop) it destroys whatever
it rented and waits to see it gone before exiting.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
from pathlib import Path

from assetpipe.config import PROJECT_ROOT, ConfigError, get_settings
from assetpipe.db.engine import get_engine
from assetpipe.gates.service import Gates
from assetpipe.providers import build_providers
from assetpipe.gpuhost import api, host
from assetpipe.gpuhost.manager import Manager, run_forever
from assetpipe.gpuhost.sessions import Store
from assetpipe.gpuhost.vast import HttpsTransport, Vast

log = logging.getLogger("assetpipe.gpuhost")


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    try:
        settings = get_settings()
    except ConfigError as exc:
        log.error("%s", exc)
        return 2
    if not settings.vast_api_key:
        log.error("VAST_API_KEY is not set: the manager cannot rent without it")
        return 2

    state = host.scratch_dir()
    access = host.Access(
        key=host.usable_key(settings.vast_ssh_key, state),
        state_dir=state,
        gpu_dir=Path(os.environ.get("GPU_DIR", PROJECT_ROOT / "gpu")),
    )
    transport = HttpsTransport(settings.vast_api_key)
    transport.warm()
    # The gates service, for suggest mode's timeout (decision 0012)
    gates = Gates(build_providers(settings), settings.profiles_dir)
    store = Store(get_engine(), gates, settings.judge_max_regenerates)
    manager = Manager(settings, store, Vast(transport), access)

    stop = threading.Event()
    for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, lambda signum, frame: stop.set())

    server = api.serve(manager)
    threading.Thread(target=server.serve_forever, name="api", daemon=True).start()
    log.info("gpu-manager listening on :%d; image %s; start at %d waiting, release after %d min idle",
             api.PORT, manager.image, settings.gpu_batch_start, settings.gpu_idle_minutes)
    try:
        run_forever(manager, stop)
    finally:
        server.shutdown()
    log.info("gpu-manager stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
