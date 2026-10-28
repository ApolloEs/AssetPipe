"""Cancelling a job at any step, and holding GPU work back after a release (migration 0008)."""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from assetpipe.cancel import NotCancellable, cancel_job
from assetpipe.gpuhost.sessions import (
    close_session,
    hold_since,
    read_demand,
    start_session,
)
from assetpipe.queue.tasks import (
    LeaseLost,
    NewTask,
    Outcome,
    claim,
    complete,
    enqueue,
    register_worker,
    renew,
)

LEASE = timedelta(seconds=30)


@pytest.fixture(autouse=True)
def worker(engine: Engine) -> None:
    with engine.begin() as conn:
        register_worker(conn, "w", "host", 1)


def make_job(engine: Engine, provider: str = "trellis2", status: str = "QUEUED") -> UUID:
    with engine.begin() as conn:
        return conn.execute(
            text(
                """
                INSERT INTO jobs (idempotency_key, prompt, profile, declared_size_meters,
                                  provider, seed, requested_mode, status)
                VALUES (gen_random_uuid()::text, 'a crate', 'prop', 0.6, :provider, 1, 'single', :status)
                RETURNING id
                """
            ),
            {"provider": provider, "status": status},
        ).scalar_one()


def part(engine: Engine, job_id: UUID, status: str = "GENERATING") -> UUID:
    with engine.begin() as conn:
        return conn.execute(
            text("INSERT INTO part_jobs (job_id, name, source_image_path, status) "
                 "VALUES (:j, 'whole', 'x.png', :s) RETURNING id"),
            {"j": job_id, "s": status},
        ).scalar_one()


def task(engine: Engine, stage: str, job_id: UUID, part_job_id: UUID | None = None) -> UUID:
    with engine.begin() as conn:
        return enqueue(conn, NewTask(stage, job_id, part_job_id))


def statuses(engine: Engine, job_id: UUID) -> tuple:
    with engine.connect() as conn:
        job = conn.execute(text("SELECT status, cancelled_at, cancel_reason FROM jobs WHERE id = :id"),
                           {"id": job_id}).one()
        parts = conn.execute(text("SELECT status FROM part_jobs WHERE job_id = :id"), {"id": job_id}).scalars().all()
        tasks = conn.execute(text("SELECT status FROM tasks WHERE job_id = :id"), {"id": job_id}).scalars().all()
    return job, parts, tasks


def test_a_queued_job_is_cancelled_with_its_tasks(engine: Engine) -> None:
    job_id = make_job(engine)
    task(engine, "concept", job_id)
    task(engine, "classify", job_id)
    with engine.begin() as conn:
        assert cancel_job(conn, job_id, "  changed my mind ") == 2
    job, _, tasks = statuses(engine, job_id)
    assert job.status == "KILLED" and job.cancelled_at is not None and job.cancel_reason == "changed my mind"
    assert tasks == ["cancelled", "cancelled"]
    with engine.connect() as conn:
        assert read_demand(conn).waiting == 0  # its GPU demand is gone at once


def test_a_job_at_the_asset_gate_loses_its_part(engine: Engine) -> None:
    job_id = make_job(engine, status="IN_PROGRESS")
    part(engine, job_id, "ASSET_REVIEW")
    with engine.begin() as conn:
        assert cancel_job(conn, job_id) == 0
    job, parts, _ = statuses(engine, job_id)
    assert job.status == "KILLED" and job.cancel_reason is None and parts == ["KILLED"]


def test_a_running_task_loses_its_lease_and_writes_nothing(engine: Engine) -> None:
    job_id = make_job(engine, status="IN_PROGRESS")
    part_id = part(engine, job_id, "GENERATING")
    task(engine, "mesh", job_id, part_id)
    with engine.begin() as conn:
        lease = claim(conn, "w", LEASE)
    with engine.begin() as conn:
        cancel_job(conn, job_id)
    with engine.begin() as conn:
        assert renew(conn, lease, LEASE) is False  # the heartbeat finds out
    wrote = []
    with pytest.raises(LeaseLost), engine.begin() as conn:
        complete(conn, lease, Outcome(apply=lambda c: wrote.append(True)))
    assert wrote == []
    _, parts, tasks = statuses(engine, job_id)
    assert parts == ["KILLED"] and tasks == ["cancelled"]


def test_a_finished_job_cannot_be_cancelled(engine: Engine) -> None:
    job_id = make_job(engine, status="DONE")
    with pytest.raises(NotCancellable, match="already DONE"), engine.begin() as conn:
        cancel_job(conn, job_id)


def test_cancelled_tasks_must_be_finished(engine: Engine) -> None:
    job_id = make_job(engine)
    task_id = task(engine, "concept", job_id)
    with pytest.raises(IntegrityError), engine.begin() as conn:
        conn.execute(text("UPDATE tasks SET status = 'cancelled' WHERE id = :id"), {"id": task_id})


def test_a_cancel_time_needs_a_killed_job(engine: Engine) -> None:
    job_id = make_job(engine)
    with pytest.raises(IntegrityError), engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET cancelled_at = now() WHERE id = :id"), {"id": job_id})


def held_release(engine: Engine) -> UUID:
    """A session released while work waited, holding it back."""
    with engine.begin() as conn:
        session_id = start_session(conn, "auto", state="booting", instance_id=1, holds_waiting_work=True)
        conn.execute(text("UPDATE gpu_sessions SET contract_at = now() WHERE id = :id"), {"id": session_id})
        close_session(conn, session_id, "ended", "Release now was pressed, holding the waiting jobs back")
    return session_id


def test_work_waiting_before_a_holding_release_is_held_and_new_work_is_not(engine: Engine) -> None:
    old = make_job(engine)
    task(engine, "concept", old)
    held_release(engine)
    with engine.connect() as conn:
        demand = read_demand(conn, hold_since(conn))
    assert (demand.waiting, demand.held) == (1, 1)
    # A gate accept on a held job, or a new prompt, makes a task after the release: it counts
    task(engine, "mesh", old, part(engine, old))
    new = make_job(engine)
    task(engine, "concept", new)
    with engine.connect() as conn:
        demand = read_demand(conn, hold_since(conn))
    assert (demand.waiting, demand.held) == (2, 0)


def test_a_later_rental_ends_the_hold_but_a_failed_attempt_does_not(engine: Engine) -> None:
    held_release(engine)
    with engine.begin() as conn:
        failed = start_session(conn, "auto")
        close_session(conn, failed, "failed", "every offer tried was gone")
        assert hold_since(conn) is not None
        rented = start_session(conn, "run_now", state="booting", instance_id=2)
        conn.execute(text("UPDATE gpu_sessions SET contract_at = now() WHERE id = :id"), {"id": rented})
        assert hold_since(conn) is None
