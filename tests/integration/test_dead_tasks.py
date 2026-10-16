"""A task that runs out of attempts fails its owner, in the same transaction.

Two ways a task dies: its last attempt fails (worker -> fail()), or its last
attempt's lease expires (sweeper -> sweep()). Either way the job (concept
stage) or the part, and with it a single-mode job, must end FAILED rather
than look alive forever.
"""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from assetpipe.config import Settings
from assetpipe.queue.sweeper import run_sweep
from assetpipe.queue.tasks import NewTask, Outcome, claim, enqueue, register_worker
from assetpipe.worker.stage import StageContext
from assetpipe.worker.worker import mark_owners_failed, run_once


@pytest.fixture(autouse=True)
def worker(engine: Engine, settings: Settings) -> None:
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test-host", 1)


def broken(ctx: StageContext) -> Outcome:
    raise RuntimeError("generator crashed")


def add_task(engine: Engine, task: NewTask, *, max_attempts: int) -> UUID:
    with engine.begin() as conn:
        task_id = enqueue(conn, task)
        conn.execute(
            text("UPDATE tasks SET max_attempts = :n WHERE id = :id"),
            {"n": max_attempts, "id": task_id},
        )
    return task_id


def set_status(engine: Engine, table: str, row_id: UUID, status: str) -> None:
    with engine.begin() as conn:
        conn.execute(text(f"UPDATE {table} SET status = :s WHERE id = :id"), {"s": status, "id": row_id})


def status_of(engine: Engine, table: str, row_id: UUID) -> str:
    with engine.connect() as conn:
        return conn.execute(
            text(f"SELECT status FROM {table} WHERE id = :id"), {"id": row_id}
        ).scalar_one()


@pytest.fixture
def processing_part(engine: Engine, job_id: UUID, part_job_id: UUID) -> UUID:
    """A single-mode job past both gates, its one part being processed.

    Past the asset gate a part always has its up axis (migration 0003).
    """
    set_status(engine, "jobs", job_id, "IN_PROGRESS")
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE part_jobs SET status = 'PROCESSING', raw_up_axis = '+Y' WHERE id = :id"),
            {"id": part_job_id},
        )
    return part_job_id


# --- last attempt fails (worker -> fail) ------------------------------------------


def test_dead_concept_task_fails_its_job(engine: Engine, settings: Settings, job_id: UUID) -> None:
    task_id = add_task(engine, NewTask("concept", job_id), max_attempts=1)

    run_once(engine, settings, {"concept": broken})

    assert status_of(engine, "tasks", task_id) == "dead"
    assert status_of(engine, "jobs", job_id) == "FAILED"


def test_dead_part_task_fails_its_part_and_single_mode_job(
    engine: Engine, settings: Settings, job_id: UUID, processing_part: UUID
) -> None:
    task_id = add_task(engine, NewTask("normalize", job_id, processing_part), max_attempts=1)

    run_once(engine, settings, {"normalize": broken})

    assert status_of(engine, "tasks", task_id) == "dead"
    assert status_of(engine, "part_jobs", processing_part) == "FAILED"
    assert status_of(engine, "jobs", job_id) == "FAILED"


def test_a_failure_with_attempts_left_leaves_the_owner_alone(
    engine: Engine, settings: Settings, job_id: UUID
) -> None:
    task_id = add_task(engine, NewTask("concept", job_id), max_attempts=3)

    run_once(engine, settings, {"concept": broken})

    assert status_of(engine, "tasks", task_id) == "queued"
    assert status_of(engine, "jobs", job_id) == "QUEUED"


def test_an_owner_already_finished_is_not_overwritten(
    engine: Engine, settings: Settings, job_id: UUID
) -> None:
    add_task(engine, NewTask("concept", job_id), max_attempts=1)
    set_status(engine, "jobs", job_id, "KILLED")

    run_once(engine, settings, {"concept": broken})

    assert status_of(engine, "jobs", job_id) == "KILLED"


# --- last attempt's lease expires (sweeper -> sweep) -------------------------------


def claim_and_expire(engine: Engine, settings: Settings) -> UUID:
    with engine.begin() as conn:
        lease = claim(conn, settings.worker_id, timedelta(seconds=30))
        assert lease is not None
        conn.execute(
            text(
                "UPDATE tasks SET lease_expires_at = clock_timestamp() - interval '1 second' "
                "WHERE id = :id"
            ),
            {"id": lease.task_id},
        )
    return lease.task_id


def test_swept_last_attempt_fails_its_part_and_job(
    engine: Engine, settings: Settings, job_id: UUID, processing_part: UUID
) -> None:
    add_task(engine, NewTask("normalize", job_id, processing_part), max_attempts=1)
    task_id = claim_and_expire(engine, settings)

    assert run_sweep(engine, on_dead=mark_owners_failed) == 1

    assert status_of(engine, "tasks", task_id) == "dead"
    assert status_of(engine, "part_jobs", processing_part) == "FAILED"
    assert status_of(engine, "jobs", job_id) == "FAILED"


def test_swept_task_with_attempts_left_backs_off(
    engine: Engine, settings: Settings, job_id: UUID
) -> None:
    add_task(engine, NewTask("concept", job_id), max_attempts=3)
    task_id = claim_and_expire(engine, settings)

    assert run_sweep(engine, on_dead=mark_owners_failed) == 1

    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT status, run_after - clock_timestamp() AS delay FROM tasks WHERE id = :id"),
            {"id": task_id},
        ).one()
    assert row.status == "queued"
    # Same backoff as a failed attempt: 10s after the first, so a task that
    # kills its worker is not handed straight to the next one.
    assert timedelta(seconds=8) < row.delay <= timedelta(seconds=10)
    assert status_of(engine, "jobs", job_id) == "QUEUED"
