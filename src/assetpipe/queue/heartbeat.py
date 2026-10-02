"""Lease heartbeat: keeps a claimed task's lease alive while its stage runs

A LeaseKeeper renews the lease from a background thread on its own pooled connection
so a renewal commits even while the stage's own transaction is open. It is advisory
that the database fence in queue/tasks.py is the authority and a lost lease is rejected
no matter what this thead thinks.
The keeper's job is to make the worker Notice and stop early

"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from types import TracebackType

from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from assetpipe.queue.tasks import Lease, renew


log = logging.getLogger(__name__)


class LeaseKeeper:
    def __init__(
            self,
            engine: Engine,
            lease: Lease,
            *,
            claimed_at: float,
            lease_for: timedelta,
            interval: timedelta,
            clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if interval * 2 >= lease_for:
            raise ValueError("Heartbeat interval must be under half the lease duration")

        self._engine = engine
        self._lease = lease
        self._lease_for = lease_for
        self._interval = interval.total_seconds()
        self._clock = clock

        self._lock = threading.Lock()
        # The latest moment the lease is still still valid on the server, on the monotonic clock.
        # Measured from when the request was sent, so it can only err early, never late
        self._valid_until = claimed_at + lease_for.total_seconds()
        self._reason: str | None = None

        self._lost = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"lease-{lease.task_id}", daemon=True
        )


    # WORKER CALLS --------------------------------------------------------------------------------------------

    def should_abort(self) -> bool:
        """True once the lease is lost or can no longer be trusted
        
        Checks the deadline itself instead of trusting the thread alone,
        a heartbeat stuck on an unreachable database cannot flag anything
        """
        if self._lost.is_set():
            return True
        if self._clock() >= self._deadline():
            self._mark_lost("could not renew before the lease expires")
            return True
        return False

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def __enter__(self) -> LeaseKeeper:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()
        # A beat blocked on the network may outlive this
        # the thread is a daemon and nothing it could still do is trusted anyway
        self._thread.join(timeout=self._interval)


    # INTERVAL ------------------------------------------------------------------------------------------------------

    def _deadline(self) -> float:
        # Abort one interval early. Its better to give up a live lease than to keep working on one already reclaimed
        with self._lock:
            return self._valid_until - self._interval

    def _mark_lost(self, reason: str) -> None:
        with self._lock:
            if self._reason is None:
                self._reason = reason
        self._lost.set()

    def _run(self) -> None:
        while True:
            # Wake for the next beat or at the deadline if that comes sooner
            timeout = max (0.0, min(self._interval, self._deadline() - self._clock()))
            if self._stop.wait(timeout):
                return
            if self.should_abort():
                return
            self._beat()

    def _beat(self) -> None:
        sent = self._clock()
        try:
            with self._engine.begin() as conn:
                held = renew(conn, self._lease, self._lease_for)
        except SQLAlchemyError as exc:
            # Keep trying, should_abort() enforces the deadline in the meantime
            log.warning("heartbeat for task %s failed: %s", self._lease.task_id, exc)
            return

        if not held:
            self._mark_lost("lease no longer held")
            return
        with self._lock:
            self._valid_until = sent + self._lease_for.total_seconds()