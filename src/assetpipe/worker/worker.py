"""The worker loop: claim a task->run its stage under a lease->report the outcome

worker side. While a stage runs, a LeaseKeeper renews the lease.
If the lease is lost, the stage is stopped (run_subprocess kills its tool and raises Aborted)
the attempt's workdir is deleted nothing is written and the worker goes back to polling

The worker knows no stage by name: `stages` maps stage names to functions and is passed in 
so tests can run it with fakes.
"""

from __future__ import annotations

import logging
import os
import shutil
import socket
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from sqlalchemy import Connection, Engine, text

from assetpipe.config import Settings
from assetpipe.queue.heartbeat import LeaseKeeper
from assetpipe.queue.sweeper import start_sweeper
from assetpipe.queue.tasks import (
    DeadTask,
    Lease,
    LeaseLost,
    claim,
    complete,
    fail,
    register_worker,
    stop_worker,
    touch_worker,
)
from assetpipe.worker.stage import Aborted, Stage, StageContext

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Route:
    """Which tasks of its stages this worker claims (claim()'s provider filters),
    and whether it may claim at all right now: the GPU worker claims only while
    the GPU answers ready, so its tasks wait instead of failing."""

    providers: Sequence[str] | None = None
    exclude_providers: Sequence[str] | None = None
    ready: Callable[[], bool] = lambda: True


ANY = Route()


def mark_owners_failed(conn: Connection, dead: Sequence[DeadTask]) -> None:
    """A task out of attempts fails whatever it was working for.

    Runs inside the transaction that marked the tasks dead, so a task can never
    be dead while its job or part still looks alive. The status guards make it
    a no-op for owners already finished, killed or failed.
    """
    for task in dead:
        if task.stage == "classify":
            # A suggestion is optional: the gate simply pre-selects nothing.
            # The job itself is never failed for it.
            conn.execute(
                text(
                    """
                    UPDATE jobs SET classifier_status = 'failed'
                    WHERE id = :id AND classifier_status = 'not_run'
                    """
                ),
                {"id": task.job_id},
            )
            continue
        if task.part_job_id is None:
            # The job-level stages that move it on: concept for a QUEUED job,
            # kit_plan for a PLANNING one.
            conn.execute(
                text("UPDATE jobs SET status = 'FAILED' WHERE id = :id AND status IN ('QUEUED', 'PLANNING')"),
                {"id": task.job_id},
            )
            continue

        conn.execute(
            text(
                """
                UPDATE part_jobs SET status = 'FAILED'
                WHERE id = :id AND status IN ('GENERATING', 'ASSET_REVIEW', 'PROCESSING')
                """
            ),
            {"id": task.part_job_id},
        )
        # The job fails once none of its parts can still succeed. In single
        # mode that is as soon as its one part fails.
        conn.execute(
            text(
                """
                UPDATE jobs SET status = 'FAILED'
                WHERE id = :id AND status = 'IN_PROGRESS'
                  AND NOT EXISTS (
                      SELECT 1 FROM part_jobs
                      WHERE job_id = :id AND status NOT IN ('FAILED', 'REJECTED')
                  )
                """
            ),
            {"id": task.job_id},
        )

def attempt_dir(settings: Settings, lease: Lease) -> Path:
    """This attempt's private directory. tokens never repeat so it is always new"""
    return settings.storage_dir / "tasks" / str(lease.task_id) / str(lease.token)

def run_once(engine: Engine, settings: Settings, stages: Mapping[str, Stage], route: Route = ANY) -> bool:
    """Claim and run at most one task. Return false if there was nothing to claim"""
    lease_for = timedelta(seconds=settings.lease_seconds)
    if not route.ready():
        return False

    claimed_at = time.monotonic() # before the claim is sent (see LeaseKeeper)
    with engine.begin() as conn:
        lease = claim(
            conn, settings.worker_id, lease_for, stages=list(stages),
            providers=route.providers, exclude_providers=route.exclude_providers,
        )
    if lease is None:
        return False

    workdir = attempt_dir(settings, lease)
    workdir.mkdir(parents=True, exist_ok=True)

    with LeaseKeeper(
        engine,
        lease,
        claimed_at=claimed_at,
        lease_for=lease_for,
        interval=timedelta(seconds=settings.heartbeat_seconds),
    ) as keeper:
        ctx = StageContext(
            lease=lease,
            workdir=workdir,
            engine=engine,
            settings=settings,
            should_abort=keeper.should_abort,
        )
        try:
            stage = stages.get(lease.stage)
            if stage is None:
                raise LookupError(f"no handler for this stage {lease.stage!r}")
            outcome = stage(ctx)
            ctx.check() 
            with engine.begin() as conn:
                complete(conn, lease, outcome)

        except (Aborted, LeaseLost) as exc:
            _discard(workdir)
            log.warning(
                "abandoned task %s (token %d): %s",
                lease.task_id, lease.token, keeper.reason or exc,
            )
            return True

        except Exception as exc:
            _discard(workdir)
            if keeper.should_abort():
                # The lease is gone
                log.warning("task %s failed its lease: %s", lease.task_id, exc)
            else:
                _record_failure(engine, lease, exc)
            return True

        except BaseException:
            # Ctrl+C mid-stage. clean up our files and let the lease expire
            # The sweeper requeues the task, exactly as after a crash
            _discard(workdir)
            raise

    log.info("task %s (%s) completed", lease.task_id, lease.stage)
    return True

def run_forever(
        engine: Engine,
        settings: Settings,
        stages: Mapping[str, Stage],
        *,
        route: Route = ANY,
        stop: threading.Event | None = None,
        idle_sleep: float = 1.0,
) -> None:
    """Poll for tasks until `stop` is set (graceful) or Ctrl+C (immediate)"""
    stop = stop or threading.Event()

    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, socket.gethostname(), os.getpid())
    sweeper = start_sweeper(
        engine, timedelta(seconds=settings.sweep_seconds), on_dead=mark_owners_failed
    )
    log.info("worker %s started", settings.worker_id)

    last_touch = time.monotonic()
    try:
        while not stop.is_set():
            try:
                worked = run_once(engine, settings, stages, route)
                # Idle: say so, once per heartbeat interval, so the dashboard
                # can tell an idle worker from a dead one.
                if not worked and time.monotonic() - last_touch >= settings.heartbeat_seconds:
                    with engine.begin() as conn:
                        touch_worker(conn, settings.worker_id)
                    last_touch = time.monotonic()
            except Exception:
                # e.g. the database is down. never let one bad pass end the worker
                log.exception("worker loop error, backing off...")
                worked = False
            if not worked:
                stop.wait(idle_sleep)
    finally:
        sweeper.shutdown(wait=False)
        try:
            with engine.begin() as conn:
                stop_worker(conn, settings.worker_id)
        except Exception:
            log.exception("could not mark worker %s stopped", settings.worker_id)
        log.info("worker %s stopped", settings.worker_id)

def _discard(workdir: Path) -> None:
    """Delete an attempts files. retries because on windows a just killed tool can keep a file open for a moment after it exists"""
    for _ in range(20):
        shutil.rmtree(workdir, ignore_errors=True)
        if not workdir.exists():
            return
        time.sleep(0.1)
    # Harmless (no other attempt uses this directory) but never silent
    log.warning("could not fully delete %s", workdir)

def _record_failure(engine: Engine, lease: Lease, exc: Exception) -> None:
    error = f"{type(exc).__name__}: {exc}"
    try:
        with engine.begin() as conn:
            fail(conn, lease, error, on_dead=mark_owners_failed)
    except LeaseLost:
        log.warning("task %s failed after losing its lease, not recorded", lease.task_id)
        return
    log.error("task %s attempt %d failed: %s", lease.task_id, lease.attempt, error)
