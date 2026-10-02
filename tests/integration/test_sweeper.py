"""The sweeper against a real Postgres: what it reclaims, and when it runs."""

from __future__ import annotations

import time
from datetime import timedelta
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from assetpipe.queue.sweeper import run_sweep, start_sweeper
from assetpipe.queue.tasks import NewTask, claim, enqueue, register_worker

WORKER_A = "worker-a"
LEASE = timedelta(seconds=30)


@pytest.fixture(autouse=True)
def worker(engine: Engine) -> None:
    with engine.begin() as conn:
        register_worker(conn, WORKER_A, "test-host", 1)


def leased_tasks(engine: Engine, job_id: UUID, part_job_id: UUID, n: int) -> list[UUID]:
    with engine.begin() as conn:
        for _ in range(n):
            enqueue(conn, NewTask("normalize", job_id, part_job_id))
    ids = []
    for _ in range(n):
        with engine.begin() as conn:
            lease = claim(conn, WORKER_A, LEASE)
        assert lease is not None
        ids.append(lease.task_id)
    return ids


def expire(engine: Engine, task_id: UUID) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE tasks SET lease_expires_at = clock_timestamp() - interval '1 second' "
                "WHERE id = :id"
            ),
            {"id": task_id},
        )


def status(engine: Engine, task_id: UUID) -> str:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT status FROM tasks WHERE id = :id"), {"id": task_id}
        ).scalar_one()


def test_run_sweep_reclaims_only_expired_leases(
    engine: Engine, job_id: UUID, part_job_id: UUID
) -> None:
    expired_1, expired_2, live = leased_tasks(engine, job_id, part_job_id, 3)
    expire(engine, expired_1)
    expire(engine, expired_2)

    assert run_sweep(engine) == 2
    assert [status(engine, t) for t in (expired_1, expired_2, live)] == [
        "queued",
        "queued",
        "leased",
    ]
    assert run_sweep(engine) == 0  # nothing left to do: sweeping is idempotent


def test_start_sweeper_sweeps_immediately(
    engine: Engine, job_id: UUID, part_job_id: UUID
) -> None:
    (task_id,) = leased_tasks(engine, job_id, part_job_id, 1)
    expire(engine, task_id)

    # An hour-long interval: only the startup sweep can reclaim it in time.
    scheduler = start_sweeper(engine, every=timedelta(hours=1))
    try:
        end = time.monotonic() + 3
        while status(engine, task_id) != "queued" and time.monotonic() < end:
            time.sleep(0.05)
        assert status(engine, task_id) == "queued"
    finally:
        scheduler.shutdown(wait=True)
