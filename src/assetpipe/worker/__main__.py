"""Run a worker.

    uv run --env-file .env python -m assetpipe.worker

The worker claims only the stages build_stages provides, so a task for a
stage not written yet waits in the queue instead of failing.

WORKER_ROLE picks which tasks of those it claims: "general" (the default)
everything but a GPU provider's concept and mesh tasks; "gpu" only those,
and only while the GPU answers ready (the gpu-worker compose service).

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
import time
from collections.abc import Callable, Mapping, Sequence
from types import FrameType

from sqlalchemy.exc import OperationalError

from assetpipe.classifier import build_classifier
from assetpipe.judge import build_judge
from assetpipe.kits import build_planner
from assetpipe.llm.config import JUDGE_ROLES
from assetpipe.config import ConfigError, get_settings
from assetpipe.db.engine import get_engine
from assetpipe.db.schema import SchemaOutOfDate, check_schema
from assetpipe.providers import GPU_PROVIDERS, build_providers
from assetpipe.providers.base import Provider
from assetpipe.queue.tasks import PROVIDER_STAGES
from assetpipe.stages import build_stages
from assetpipe.worker.stage import Stage
from assetpipe.worker.worker import Route, run_forever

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


class HealthGate:
    """True while every GPU provider answers healthy; asks at most every `every` seconds.

    The GPU worker checks it before each claim, so while the GPU is down or
    still booting its tasks stay queued instead of spending their attempts.
    """

    def __init__(self, providers: Sequence[Provider], every: float = 10.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.providers, self.every, self.clock = list(providers), every, clock
        self.checked_at: float | None = None
        self.ok = False

    def __call__(self) -> bool:
        now = self.clock()
        if self.checked_at is None or now - self.checked_at >= self.every:
            health = [p.health() for p in self.providers]
            ok = all(h.ok for h in health)
            if ok != self.ok:
                detail = "; ".join(h.detail for h in health)
                log.info("GPU %s: %s", "ready, claiming" if ok else "not ready, waiting", detail)
            self.ok, self.checked_at = ok, now
        return self.ok


def route_for(
    role: str, stages: dict[str, Stage], providers: Mapping[str, Provider]
) -> tuple[dict[str, Stage], Route]:
    """The stages a worker of this role runs, and which of their tasks it claims."""
    if role == "gpu":
        gpu = [providers[name] for name in GPU_PROVIDERS if name in providers]
        return (
            {name: stage for name, stage in stages.items() if name in PROVIDER_STAGES},
            Route(providers=GPU_PROVIDERS, ready=HealthGate(gpu)),
        )
    return stages, Route(exclude_providers=GPU_PROVIDERS)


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
    judges = {role: build_judge(role, settings) for role in JUDGE_ROLES}
    for role, judge in judges.items():
        log.info("%s: %s", role, judge.version if judge else "no key: gates wait for a person")

    planner = build_planner(settings)
    log.info("kit_planner: %s", planner.version if planner else "no key: the plan gate opens with one row")

    stages, route = route_for(settings.worker_role, build_stages(providers, classifier, judges, planner), providers)
    log.info("worker %s (%s) handles: %s", settings.worker_id, settings.worker_role, ", ".join(stages))

    stop = threading.Event()
    install_stop_handlers(stop)
    try:
        run_forever(engine, settings, stages, route=route, stop=stop)
    except KeyboardInterrupt:
        log.warning("stopped at once; a running task's lease will expire and be retried")
        return 130  # the conventional exit code after Ctrl+C
    return 0


if __name__ == "__main__":
    sys.exit(main())
