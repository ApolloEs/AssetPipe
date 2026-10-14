"""Workers claim only stages they can run; workers refuse an un-migrated database."""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID

import pytest
from sqlalchemy import Engine, create_engine, make_url, text

from assetpipe.config import Settings
from assetpipe.db import schema
from assetpipe.db.schema import SchemaOutOfDate, check_schema, current_revision, expected_revision
from assetpipe.queue.tasks import NewTask, Outcome, claim, enqueue, register_worker
from assetpipe.worker.worker import run_once

LEASE = timedelta(seconds=30)


@pytest.fixture(autouse=True)
def worker(engine: Engine, settings: Settings) -> None:
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test-host", 1)


def status_of(engine: Engine, task_id: UUID) -> str:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT status FROM tasks WHERE id = :id"), {"id": task_id}
        ).scalar_one()


# --- stage routing ---------------------------------------------------------------


def test_claim_only_takes_listed_stages(
    engine: Engine, settings: Settings, job_id: UUID, part_job_id: UUID
) -> None:
    with engine.begin() as conn:
        normalize = enqueue(conn, NewTask("normalize", job_id, part_job_id))
        concept = enqueue(conn, NewTask("concept", job_id))

    with engine.begin() as conn:
        lease = claim(conn, settings.worker_id, LEASE, stages=["concept", "mesh"])
    assert lease is not None and lease.task_id == concept  # the older normalize was skipped

    with engine.begin() as conn:
        assert claim(conn, settings.worker_id, LEASE, stages=["concept", "mesh"]) is None
        assert claim(conn, settings.worker_id, LEASE, stages=[]) is None
    assert status_of(engine, normalize) == "queued"


def test_none_still_claims_any_stage(
    engine: Engine, settings: Settings, job_id: UUID, part_job_id: UUID
) -> None:
    with engine.begin() as conn:
        task_id = enqueue(conn, NewTask("normalize", job_id, part_job_id))
        lease = claim(conn, settings.worker_id, LEASE)
    assert lease is not None and lease.task_id == task_id


def test_a_stage_nobody_handles_waits_instead_of_failing(
    engine: Engine, settings: Settings, job_id: UUID, part_job_id: UUID
) -> None:
    """The bug this fixes: an accepted asset's normalize task used to die."""
    with engine.begin() as conn:
        task_id = enqueue(conn, NewTask("normalize", job_id, part_job_id))

    for _ in range(4):  # more than max_attempts
        assert run_once(engine, settings, {"concept": lambda ctx: Outcome()}) is False

    assert status_of(engine, task_id) == "queued"
    with engine.connect() as conn:
        part = conn.execute(
            text("SELECT status FROM part_jobs WHERE id = :id"), {"id": part_job_id}
        ).scalar_one()
    assert part == "GENERATING"  # untouched, not FAILED


# --- schema check ------------------------------------------------------------------


def test_a_migrated_database_passes(engine: Engine) -> None:
    assert current_revision(engine) == expected_revision()
    check_schema(engine)


def test_a_database_behind_the_code_is_refused(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(schema, "expected_revision", lambda: "9999")
    with pytest.raises(SchemaOutOfDate, match="expects 9999: run `uv run"):
        check_schema(engine)


def test_a_never_migrated_database_is_refused(test_db_url: str) -> None:
    url = make_url(test_db_url)
    name = f"{url.database}_unmigrated"
    admin = create_engine(url, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    empty = create_engine(url.set(database=name))
    try:
        assert current_revision(empty) is None
        with pytest.raises(SchemaOutOfDate, match="no migrations"):
            check_schema(empty)
    finally:
        empty.dispose()
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE "{name}"'))
        admin.dispose()
