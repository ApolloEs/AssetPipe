"""Run a worker.

    uv run --env-file .env python -m assetpipe.worker

The worker claims only the stages build_stages provides, so a task for a
stage not written yet waits in the queue instead of failing.

Stopping:
- The first SIGTERM (what `docker stop` sends; Ctrl+Break on Windows)
  finishes the current task, then exits.
- A second one, or Ctrl+C, stops at once: the running tool is killed, the
  attempt's files are deleted, and the lease is left to expire. The sweeper
  then requeues the task, exactly as after a crash.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
from collections.abc import Callable
from types import FrameType

from sqlalchemy.exc import OperationalError

from assetpipe.classifier import build_classifier
from assetpipe.config import ConfigError, get_settings
from assetpipe.db.engine import get_engine
from assetpipe.db.schema import SchemaOutOfDate, check_schema
from assetpipe.providers import build_providers
from assetpipe.stages import build_stages
from assetpipe.worker.worker import run_forever

log = logging.getLogger("assetpipe.worker")


def make_stop_handler(stop: threading.Event) -> Callable[[int, FrameType | None], None]:
    """First signal: finish the current task. Second: stop now."""

    def on_signal(signum: int, frame: FrameType | None) -> None:
        if stop.is_set():
            # Raised in the main thread, it unwinds run_once's BaseException
            # path: the tool is killed and the workdir deleted.
            raise KeyboardInterrupt
        log.warning("stop requested: finishing the current task (send again to stop now)")
        stop.set()

    return on_signal


def install_stop_handlers(stop: threading.Event) -> None:
    handler = make_stop_handler(stop)
    for name in ("SIGTERM", "SIGBREAK"):  # SIGBREAK exists only on Windows
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, handler)


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    # APScheduler logs every sweep at INFO; keep only its warnings and errors.
    logging.getLogger("apscheduler").setLevel(logging.WARNING)

    try:
        settings = get_settings()
    except ConfigError as exc:
        log.error("%s", exc)
        return 2

    engine = get_engine()
    try:
        check_schema(engine)
    except SchemaOutOfDate as exc:
        log.error("%s", exc)
        return 2
    except OperationalError as exc:
        log.error("the database is not reachable (is Docker running?): %s", exc.orig)
        return 2

    providers = build_providers(settings)
    for name, provider in providers.items():
        health = provider.health()
        # Start anyway: its tasks fail and retry, and this says why.
        if not health.ok:
            log.warning("provider %r is not ready: %s", name, health.detail)

    classifier = build_classifier(settings)
    log.info("classifier: %s", classifier.version)

    stages = build_stages(providers, classifier)
    log.info("worker %s handles: %s", settings.worker_id, ", ".join(stages))

    stop = threading.Event()
    install_stop_handlers(stop)
    try:
        run_forever(engine, settings, stages, stop=stop)
    except KeyboardInterrupt:
        log.warning("stopped at once; a running task's lease will expire and be retried")
        return 130  # the conventional exit code after Ctrl+C
    return 0


if __name__ == "__main__":
    sys.exit(main())
