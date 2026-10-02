"""LeaseKeeper deadline logic, with a fake clock and no database.

The background thread is never started here: these tests call should_abort()
and _beat() directly, so every moment in time is chosen by the test.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy.exc import OperationalError

from assetpipe.queue import heartbeat
from assetpipe.queue.heartbeat import LeaseKeeper
from assetpipe.queue.tasks import Lease

LEASE_FOR = timedelta(seconds=60)
INTERVAL = timedelta(seconds=15)


class FakeClock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeEngine:
    """Stands in for Engine.begin(); renew() is patched, so no SQL runs."""

    def __init__(self, *, down: bool = False) -> None:
        self.down = down

    @contextmanager
    def begin(self) -> Iterator[None]:
        if self.down:
            raise OperationalError("UPDATE tasks ...", {}, Exception("connection refused"))
        yield None


def make_lease() -> Lease:
    return Lease(
        task_id=uuid4(),
        token=1,
        worker_id="worker-a",
        stage="normalize",
        job_id=uuid4(),
        part_job_id=uuid4(),
        attempt=1,
    )


def make_keeper(clock: FakeClock, engine: FakeEngine | None = None, *, claimed_at: float = 100.0):
    return LeaseKeeper(
        engine or FakeEngine(),  # type: ignore[arg-type]
        make_lease(),
        claimed_at=claimed_at,
        lease_for=LEASE_FOR,
        interval=INTERVAL,
        clock=clock,
    )


@pytest.fixture
def renew_result(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """What the patched renew() returns; tests append to choose."""
    results: list[bool] = []
    monkeypatch.setattr(heartbeat, "renew", lambda conn, lease, lease_for: results.pop(0))
    return results


def test_rejects_an_interval_too_close_to_the_lease() -> None:
    with pytest.raises(ValueError):
        LeaseKeeper(
            FakeEngine(),  # type: ignore[arg-type]
            make_lease(),
            claimed_at=0.0,
            lease_for=timedelta(seconds=20),
            interval=timedelta(seconds=10),
        )


def test_deadline_counts_from_claim_and_aborts_one_interval_early() -> None:
    # Claimed at t=100 with a 60s lease: valid until 160, abort from 145.
    # The keeper is built later (t=103), which must not move the deadline.
    clock = FakeClock(103.0)
    keeper = make_keeper(clock, claimed_at=100.0)

    clock.now = 144.9
    assert keeper.should_abort() is False
    clock.now = 145.0
    assert keeper.should_abort() is True
    assert keeper.reason == "could not renew before the lease expires"


def test_successful_beat_extends_from_when_the_renewal_was_sent(
    renew_result: list[bool],
) -> None:
    clock = FakeClock(110.0)
    keeper = make_keeper(clock)
    renew_result.append(True)
    keeper._beat()  # sent at t=110: valid until 170, abort from 155

    clock.now = 154.9
    assert keeper.should_abort() is False
    clock.now = 155.0
    assert keeper.should_abort() is True


def test_renew_refused_means_lost_immediately(renew_result: list[bool]) -> None:
    clock = FakeClock(110.0)
    keeper = make_keeper(clock)
    renew_result.append(False)
    keeper._beat()

    assert keeper.should_abort() is True  # long before any deadline
    assert keeper.reason == "lease no longer held"


def test_unreachable_database_aborts_only_at_the_deadline() -> None:
    clock = FakeClock(110.0)
    keeper = make_keeper(clock, FakeEngine(down=True))

    keeper._beat()  # fails, logged, retried later: not yet a reason to abort
    assert keeper.should_abort() is False

    clock.now = 145.0  # no renewal ever succeeded since the claim at t=100
    assert keeper.should_abort() is True
    assert keeper.reason == "could not renew before the lease expires"


def test_first_reason_wins(renew_result: list[bool]) -> None:
    clock = FakeClock(110.0)
    keeper = make_keeper(clock)
    renew_result.append(False)
    keeper._beat()

    clock.now = 999.0  # deadline long gone as well
    assert keeper.should_abort() is True
    assert keeper.reason == "lease no longer held"
