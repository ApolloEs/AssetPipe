"""Periodic reclamation of expired leases

Runs in every worker process and in the web app. sweep() is a single UPDATE over
expired rows under row locks, so concurrent sweepers never reclaim the same task twice.
Running it everywhere means no single sweeper can die and stop reclamation
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from apscheduler.schedulers.background import BackgroundScheduler
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from assetpipe.queue.tasks import DeadTask, OnDead, sweep


log = logging.getLogger(__name__)

def run_sweep(engine: Engine, on_dead: OnDead | None = None) -> int:
    """Reclaim expired leases once. returns how many tasks were reclaimed

    on_dead is handed to sweep() and runs in its transaction, for tasks whose
    expired attempt was their last.
    """
    def report_dead(conn, dead: list[DeadTask]) -> None:
        for task in dead:
            log.error("task %s (%s) out of attempts after its lease expired", task.task_id, task.stage)
        if on_dead is not None:
            on_dead(conn, dead)

    try:
        with engine.begin() as conn:
            count = sweep(conn, on_dead=report_dead)
    except SQLAlchemyError:
        # The next run retries. A sweeper must never take its host process down
        log.exception("lease sweep failed")
        return 0

    if count:
        # Each one means a worker died or stalled mid task
        log.warning("reclaimed %d task(s) with expired leases", count)
    return count

def start_sweeper(
    engine: Engine, every: timedelta, *, on_dead: OnDead | None = None
) -> BackgroundScheduler:
    """Sweep immediately, then every `every`. Call .shutdown on the result to stop"""
    scheduler = BackgroundScheduler(daemon=True)
    scheduler.add_job(
        run_sweep,
        "interval",
        args=[engine, on_dead],
        seconds=every.total_seconds(),
        id="lease-sweeper",
        # Sweep at startup: a restarted worker reclaims its own orphans first
        next_run_time=datetime.now(),
        # One sweep at aa time per process. after a pause, one catchup run
        max_instances=1,
        coalesce=True,
        # Run late rather than skip
        misfire_grace_time=None,
    )
    scheduler.start()
    return scheduler