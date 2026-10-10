"""LeaseKeeper against a real Postgres, in real (short) time.

Leases here last 1.5s and beat every 0.1s, so the whole file runs in a few
seconds while still exercising the real thread, connection pool and SQL.
"""

from __future__ import annotations

import time
from datetime import timedelta
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from assetpipe.queue.heartbeat import LeaseKeeper
from assetpipe.queue.tasks import Lease, NewTask, claim, enqueue, register_worker, sweep

WORKER_A = "worker-a"
WORKER_B = "worker-b"
LEASE = timedelta(seconds=1.5)
BEAT = timedelta(seconds=0.1)


@pytest.fixture(autouse=True)
def workers(engine: Engine) -> None:
    with engine.begin() as conn:
        register_worker(conn, WORKER_A, "test-host", 1)
        register_worker(conn, WORKER_B, "test-host", 2)


@pytest.fixture
def task_id(engine: Engine, job_id: UUID, part_job_id: UUID) -> UUID:
    with engine.begin() as conn:
        return enqueue(conn, NewTask("normalize", job_id, part_job_id))


def claim_with_time(engine: Engine, worker_id: str) -> tuple[Lease, float]:
    claimed_at = time.monotonic()  # before the claim is sent, as the worker must
    with engine.begin() as conn:
        lease = claim(conn, worker_id, LEASE)
    assert lease is not None
    return lease, claimed_at


def keeper_for(engine: Engine, lease: Lease, claimed_at: float) -> LeaseKeeper:
    return LeaseKeeper(engine, lease, claimed_at=claimed_at, lease_for=LEASE, interval=BEAT)


def wait_until(condition, timeout: float = 2.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


def test_keeper_holds_the_lease_well_past_its_original_expiry(
    engine: Engine, task_id: UUID
) -> None:
    lease, claimed_at = claim_with_time(engine, WORKER_A)

    with keeper_for(engine, lease, claimed_at) as keeper:
        time.sleep(LEASE.total_seconds() + 0.6)  # the unrenewed lease would be gone
        assert keeper.should_abort() is False
        with engine.begin() as conn:
            assert sweep(conn) == 0  # nothing expired, so nothing to reclaim

    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT status, lease_owner FROM tasks WHERE id = :id"), {"id": task_id}
        ).one()
    assert (row.status, row.lease_owner) == ("leased", WORKER_A)


def test_keeper_notices_a_takeover_within_about_one_beat(
    engine: Engine, task_id: UUID
) -> None:
    lease_a, claimed_at = claim_with_time(engine, WORKER_A)

    with keeper_for(engine, lease_a, claimed_at) as keeper:
        # Simulate A's lease lapsing and B taking over, behind A's back.
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE tasks SET lease_expires_at = clock_timestamp() - interval '1 second' "
                    "WHERE id = :id"
                ),
                {"id": task_id},
            )
            assert sweep(conn) == 1
            conn.execute(  # skip the post-sweep backoff
                text("UPDATE tasks SET run_after = clock_timestamp() WHERE id = :id"),
                {"id": task_id},
            )
        lease_b, _ = claim_with_time(engine, WORKER_B)
        assert lease_b.token == lease_a.token + 1

        assert wait_until(keeper.should_abort, timeout=BEAT.total_seconds() * 5)
        assert keeper.reason == "lease no longer held"


def test_leaving_the_block_stops_the_thread(engine: Engine, task_id: UUID) -> None:
    lease, claimed_at = claim_with_time(engine, WORKER_A)
    keeper = keeper_for(engine, lease, claimed_at)

    with keeper:
        assert keeper._thread.is_alive()
    assert not keeper._thread.is_alive()
