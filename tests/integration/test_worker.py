"""The worker loop against a real Postgres, with fake stages.

The first test is the one addendum 3b asks for, worker side: while a stage's
external tool is running, another worker takes the task over. The first
worker must kill the tool, delete its partial files, write nothing, and
return to polling.

Timing is real but short: 3s leases, 1s heartbeats.
"""

from __future__ import annotations

import sys
import threading
import time
from datetime import timedelta
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import Connection, Engine, text

from assetpipe.config import Settings
from assetpipe.queue.tasks import NewTask, Outcome, claim, enqueue, register_worker, sweep
from assetpipe.worker.stage import StageContext, run_subprocess
from assetpipe.worker.worker import run_forever, run_once

WORKER_A = "worker-a"
WORKER_B = "worker-b"

# Appends to the file named by argv[1] every 50ms. Lives outside the workdir,
# so we can still watch it after the workdir is deleted.
TICKER = (
    "import sys, time\n"
    "while True:\n"
    "    with open(sys.argv[1], 'a') as f:\n"
    "        f.write('.')\n"
    "    time.sleep(0.05)\n"
)


@pytest.fixture(autouse=True)
def workers(engine: Engine) -> None:
    with engine.begin() as conn:
        register_worker(conn, WORKER_A, "test-host", 1)
        register_worker(conn, WORKER_B, "test-host", 2)


@pytest.fixture
def task_id(engine: Engine, job_id: UUID, part_job_id: UUID) -> UUID:
    with engine.begin() as conn:
        return enqueue(conn, NewTask("normalize", job_id, part_job_id))


# --- helpers -----------------------------------------------------------------


def task_row(engine: Engine, task_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT status, lease_owner, lease_token, last_error FROM tasks WHERE id = :id"),
            {"id": task_id},
        ).one()


def tri_count(engine: Engine, part_job_id: UUID) -> int | None:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT raw_tri_count FROM part_jobs WHERE id = :id"), {"id": part_job_id}
        ).scalar_one()


def set_tri_count(part_job_id: UUID, tris: int, applied: list[int]):
    def apply(conn: Connection) -> None:
        applied.append(tris)
        conn.execute(
            text("UPDATE part_jobs SET raw_tri_count = :tris WHERE id = :id"),
            {"tris": tris, "id": part_job_id},
        )

    return apply


def wait_for(condition, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


def stopped_ticking(ticks: Path) -> bool:
    before = ticks.stat().st_size
    time.sleep(0.3)
    return ticks.stat().st_size == before


# --- tests -------------------------------------------------------------------


def test_lost_lease_kills_the_tool_deletes_files_and_writes_nothing(
    engine: Engine, settings: Settings, job_id: UUID, part_job_id: UUID, task_id: UUID,
    tmp_path: Path,
) -> None:
    """Addendum 3b, end to end on the worker side."""
    ticks = tmp_path / "ticks"
    workdirs: list[Path] = []
    applied: list[int] = []

    def slow_stage(ctx: StageContext) -> Outcome:
        workdirs.append(ctx.workdir)
        (ctx.workdir / "partial.glb").write_bytes(b"half a mesh")
        run_subprocess([sys.executable, "-c", TICKER, str(ticks)], ctx, log_name="tool", grace=1.0)
        return Outcome(apply=set_tri_count(part_job_id, 111, applied))

    result: list[bool] = []
    worker_a = threading.Thread(
        target=lambda: result.append(run_once(engine, settings, {"normalize": slow_stage}))
    )
    worker_a.start()
    assert wait_for(ticks.exists), "the stage's tool never started"
    lease_a_token = task_row(engine, task_id).lease_token

    # Behind A's back: its lease lapses, the sweeper reclaims it, B claims it.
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
    with engine.begin() as conn:
        lease_b = claim(conn, WORKER_B, timedelta(seconds=30))
    assert lease_b is not None and lease_b.token == lease_a_token + 1

    # A must notice within about a heartbeat, then stop and go back to polling.
    worker_a.join(timeout=5)
    assert not worker_a.is_alive(), "worker A never returned from run_once"
    assert result == [True]

    assert stopped_ticking(ticks), "the tool is still running"
    assert not workdirs[0].exists(), "partial files were left behind"
    assert applied == [] and tri_count(engine, part_job_id) is None, "a stage write landed"

    row = task_row(engine, task_id)
    assert (row.status, row.lease_owner, row.lease_token) == ("leased", WORKER_B, lease_b.token)
    assert row.last_error == "lease expired"  # from the sweep; A recorded nothing


def test_successful_stage_completes_and_keeps_its_outputs(
    engine: Engine, settings: Settings, job_id: UUID, part_job_id: UUID, task_id: UUID
) -> None:
    applied: list[int] = []
    workdirs: list[Path] = []

    def good_stage(ctx: StageContext) -> Outcome:
        workdirs.append(ctx.workdir)
        (ctx.workdir / "normalized.glb").write_bytes(b"a whole mesh")
        return Outcome(
            apply=set_tri_count(part_job_id, 4800, applied),
            next_tasks=[NewTask("validate", job_id, part_job_id)],
        )

    assert run_once(engine, settings, {"normalize": good_stage}) is True

    assert task_row(engine, task_id).status == "succeeded"
    assert tri_count(engine, part_job_id) == 4800
    assert (workdirs[0] / "normalized.glb").exists()
    with engine.connect() as conn:
        queued = conn.execute(
            text("SELECT count(*) FROM tasks WHERE stage = 'validate' AND status = 'queued'")
        ).scalar_one()
    assert queued == 1


def test_failing_stage_is_recorded_with_its_message(
    engine: Engine, settings: Settings, task_id: UUID
) -> None:
    workdirs: list[Path] = []

    def broken_stage(ctx: StageContext) -> Outcome:
        workdirs.append(ctx.workdir)
        (ctx.workdir / "partial.glb").write_bytes(b"half a mesh")
        raise ValueError("mesh has 0 faces")

    assert run_once(engine, settings, {"normalize": broken_stage}) is True

    row = task_row(engine, task_id)
    assert row.status == "queued"  # attempt 1 of 3: retried after backoff
    assert row.last_error == "ValueError: mesh has 0 faces"
    assert not workdirs[0].exists()


def test_a_worker_never_claims_a_stage_it_cannot_run(
    engine: Engine, settings: Settings, task_id: UUID
) -> None:
    # It used to claim the task and fail it with "no handler"; now it waits.
    assert run_once(engine, settings, {}) is False
    row = task_row(engine, task_id)
    assert (row.status, row.last_error) == ("queued", None)


def test_nothing_to_claim_returns_false(engine: Engine, settings: Settings) -> None:
    assert run_once(engine, settings, {}) is False


def test_run_forever_works_until_stopped_then_deregisters(
    engine: Engine, settings: Settings, job_id: UUID, part_job_id: UUID, task_id: UUID
) -> None:
    stop = threading.Event()
    worker = threading.Thread(
        target=run_forever,
        args=(engine, settings, {"normalize": lambda ctx: Outcome()}),
        kwargs={"stop": stop, "idle_sleep": 0.1},
    )
    worker.start()
    try:
        assert wait_for(lambda: task_row(engine, task_id).status == "succeeded")
    finally:
        stop.set()
        worker.join(timeout=5)
    assert not worker.is_alive()

    with engine.connect() as conn:
        status = conn.execute(
            text("SELECT status FROM workers WHERE id = :id"), {"id": WORKER_A}
        ).scalar_one()
    assert status == "stopped"


def test_an_idle_worker_keeps_reporting_it_is_alive(engine: Engine, settings: Settings) -> None:
    """Without this an idle worker looks as dead as a crashed one on the dashboard."""

    def worker_times():
        with engine.connect() as conn:
            return conn.execute(
                text(
                    "SELECT started_at, last_seen_at > now() - interval '1 minute' AS recent "
                    "FROM workers WHERE id = :id"
                ),
                {"id": WORKER_A},
            ).one()

    registered_at = worker_times().started_at
    stop = threading.Event()
    worker = threading.Thread(
        target=run_forever, args=(engine, settings, {}), kwargs={"stop": stop, "idle_sleep": 0.1}
    )
    worker.start()
    try:
        # Age the row only after run_forever re-registered, or the register would refresh it.
        assert wait_for(lambda: worker_times().started_at > registered_at)
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE workers SET last_seen_at = now() - interval '1 hour' WHERE id = :id"),
                {"id": WORKER_A},
            )
        assert not worker_times().recent
        # heartbeat_seconds is 1 in the test settings.
        assert wait_for(lambda: worker_times().recent, timeout=settings.heartbeat_seconds + 3)
    finally:
        stop.set()
        worker.join(timeout=5)
