"""The lease rule (addendum 3b), proven against a real Postgres.

Each claim increments lease_token, and every later write must match it. A
worker whose lease expired or was taken over can change nothing: its renewals
fail, and its completions and failures are rejected before any stage write
runs.

Time is fast-forwarded by moving lease_expires_at into the past rather than
by sleeping, so the tests are deterministic and fast.

These tests cover the database side of 3b. The worker side (kill the
subprocess, delete partial files, return to polling) is tested with the
worker loop.
"""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID

import pytest
from sqlalchemy import Connection, Engine, text

from assetpipe.queue.tasks import (
    Lease,
    LeaseLost,
    NewTask,
    Outcome,
    claim,
    complete,
    enqueue,
    fail,
    register_worker,
    renew,
    sweep,
)

WORKER_A = "worker-a"
WORKER_B = "worker-b"
LEASE = timedelta(seconds=30)


@pytest.fixture(autouse=True)
def workers(engine: Engine) -> None:
    with engine.begin() as conn:
        register_worker(conn, WORKER_A, "test-host", 1)
        register_worker(conn, WORKER_B, "test-host", 2)


# --- helpers -----------------------------------------------------------------


def expire_lease(engine: Engine, task_id: UUID) -> None:
    """Fast-forward: the task's lease ran out a second ago."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE tasks SET lease_expires_at = clock_timestamp() - interval '1 second' "
                "WHERE id = :id"
            ),
            {"id": task_id},
        )


def make_runnable(engine: Engine, task_id: UUID) -> None:
    """Fast-forward past a retry backoff."""
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE tasks SET run_after = clock_timestamp() WHERE id = :id"),
            {"id": task_id},
        )


def task_row(engine: Engine, task_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text(
                """
                SELECT status, lease_token, lease_owner, lease_expires_at, attempts,
                       finished_at, last_error, run_after - clock_timestamp() AS delay
                FROM tasks WHERE id = :id
                """
            ),
            {"id": task_id},
        ).one()


def tri_count(engine: Engine, part_job_id: UUID) -> int | None:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT raw_tri_count FROM part_jobs WHERE id = :id"), {"id": part_job_id}
        ).scalar_one()


def count_tasks(engine: Engine, stage: str) -> int:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT count(*) FROM tasks WHERE stage = :stage"), {"stage": stage}
        ).scalar_one()


def stage_outcome(
    job_id: UUID, part_job_id: UUID, tris: int, applied: list[int]
) -> Outcome:
    """A stand-in stage result: records the part's triangle count, queues validate."""

    def apply(conn: Connection) -> None:
        applied.append(tris)
        conn.execute(
            text("UPDATE part_jobs SET raw_tri_count = :tris WHERE id = :id"),
            {"tris": tris, "id": part_job_id},
        )

    return Outcome(
        apply=apply,
        next_tasks=[NewTask(stage="validate", job_id=job_id, part_job_id=part_job_id)],
    )


def claim_one(engine: Engine, worker_id: str) -> Lease:
    with engine.begin() as conn:
        lease = claim(conn, worker_id, LEASE)
    assert lease is not None, f"{worker_id} found nothing to claim"
    return lease


# --- tests -------------------------------------------------------------------


def test_stale_worker_is_fenced_out_after_takeover(
    engine: Engine, job_id: UUID, part_job_id: UUID
) -> None:
    """The 3b scenario: A stalls, B takes over, nothing A does afterwards lands."""
    with engine.begin() as conn:
        task_id = enqueue(conn, NewTask("normalize", job_id, part_job_id))

    lease_a = claim_one(engine, WORKER_A)
    assert lease_a.task_id == task_id

    # A stalls. Its lease runs out, and the sweeper returns the task.
    expire_lease(engine, task_id)
    with engine.begin() as conn:
        assert sweep(conn) == 1
    make_runnable(engine, task_id)  # skip the post-sweep backoff

    lease_b = claim_one(engine, WORKER_B)
    assert lease_b.task_id == task_id
    assert lease_b.token == lease_a.token + 1

    # A wakes up. Its heartbeat reports the lease lost: the abort signal.
    with engine.begin() as conn:
        assert renew(conn, lease_a, LEASE) is False

    # Its completion and its failure are both refused...
    applied: list[int] = []
    with pytest.raises(LeaseLost):
        with engine.begin() as conn:
            complete(conn, lease_a, stage_outcome(job_id, part_job_id, 111, applied))
    with pytest.raises(LeaseLost):
        with engine.begin() as conn:
            fail(conn, lease_a, "stale failure")

    # ...before any stage write ran, and without touching B's lease.
    assert applied == []
    assert tri_count(engine, part_job_id) is None
    assert count_tasks(engine, "validate") == 0
    row = task_row(engine, task_id)
    assert (row.status, row.lease_owner, row.lease_token) == ("leased", WORKER_B, lease_b.token)

    # B's lease still renews, and B finishes normally.
    with engine.begin() as conn:
        assert renew(conn, lease_b, LEASE) is True
    with engine.begin() as conn:
        complete(conn, lease_b, stage_outcome(job_id, part_job_id, 222, applied))

    assert applied == [222]
    assert tri_count(engine, part_job_id) == 222
    assert count_tasks(engine, "validate") == 1
    row = task_row(engine, task_id)
    assert row.status == "succeeded"
    assert row.lease_owner is None and row.lease_expires_at is None
    assert row.finished_at is not None
    assert row.last_error == "lease expired"  # from the sweep, not A's stale fail


def test_expired_lease_is_dead_before_the_sweeper_runs(
    engine: Engine, job_id: UUID, part_job_id: UUID
) -> None:
    """An expired lease cannot be revived just because nobody swept it yet."""
    with engine.begin() as conn:
        task_id = enqueue(conn, NewTask("normalize", job_id, part_job_id))
    lease = claim_one(engine, WORKER_A)
    expire_lease(engine, task_id)

    with engine.begin() as conn:
        assert renew(conn, lease, LEASE) is False
    with pytest.raises(LeaseLost):
        with engine.begin() as conn:
            complete(conn, lease, stage_outcome(job_id, part_job_id, 111, []))

    assert tri_count(engine, part_job_id) is None
    assert task_row(engine, task_id).status == "leased"  # waiting for the sweeper


def test_failing_outcome_rolls_back_everything(
    engine: Engine, job_id: UUID, part_job_id: UUID
) -> None:
    """If the stage's writes raise, the fencing update is rolled back with them."""
    with engine.begin() as conn:
        task_id = enqueue(conn, NewTask("normalize", job_id, part_job_id))
    lease = claim_one(engine, WORKER_A)

    def broken_apply(conn: Connection) -> None:
        conn.execute(
            text("UPDATE part_jobs SET raw_tri_count = 999 WHERE id = :id"),
            {"id": part_job_id},
        )
        raise RuntimeError("stage write failed halfway")

    with pytest.raises(RuntimeError):
        with engine.begin() as conn:
            complete(conn, lease, Outcome(apply=broken_apply))

    assert tri_count(engine, part_job_id) is None
    row = task_row(engine, task_id)
    assert (row.status, row.lease_token) == ("leased", lease.token)

    # The worker still holds the lease, so it can record the failure.
    with engine.begin() as conn:
        fail(conn, lease, "stage write failed halfway")
    assert task_row(engine, task_id).status == "queued"


def test_concurrent_claims_never_share_a_task(
    engine: Engine, job_id: UUID, part_job_id: UUID
) -> None:
    """SKIP LOCKED: a second claimer skips the row the first has locked."""
    with engine.begin() as conn:
        first = enqueue(conn, NewTask("normalize", job_id, part_job_id))
        second = enqueue(conn, NewTask("normalize", job_id, part_job_id))

    with engine.connect() as c1, engine.connect() as c2:
        with c1.begin(), c2.begin():
            # A regression to plain FOR UPDATE would block here; fail fast instead.
            c2.execute(text("SET LOCAL lock_timeout = '2s'"))
            lease_1 = claim(c1, WORKER_A, LEASE)  # c1's transaction is still open...
            lease_2 = claim(c2, WORKER_B, LEASE)  # ...so c2 must skip its row

    assert lease_1 is not None and lease_2 is not None
    assert {lease_1.task_id, lease_2.task_id} == {first, second}


def test_task_retries_with_backoff_then_dies(engine: Engine, job_id: UUID) -> None:
    with engine.begin() as conn:
        task_id = enqueue(conn, NewTask("concept", job_id))

    for attempt in (1, 2, 3):
        make_runnable(engine, task_id)
        lease = claim_one(engine, WORKER_A)
        assert lease.attempt == attempt
        with engine.begin() as conn:
            fail(conn, lease, f"boom {attempt}")

        row = task_row(engine, task_id)
        if attempt < 3:
            assert row.status == "queued"
            # Exponential backoff: 10s after the first failure, 20s after the second.
            expected = timedelta(seconds=10 * 2 ** (attempt - 1))
            assert expected - timedelta(seconds=2) < row.delay <= expected
            # Still backing off, so nothing is claimable yet.
            with engine.begin() as conn:
                assert claim(conn, WORKER_A, LEASE) is None

    row = task_row(engine, task_id)
    assert row.status == "dead"
    assert row.finished_at is not None
    assert row.last_error == "boom 3"
    make_runnable(engine, task_id)
    with engine.begin() as conn:
        assert claim(conn, WORKER_A, LEASE) is None
