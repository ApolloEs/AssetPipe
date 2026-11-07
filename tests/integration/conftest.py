"""Fixtures for integration tests against a real Postgres.

Tests never touch the development database. They use `<dbname>_test` on the
same server, created on first run and migrated to head once per session.
Every table is emptied before each test.

Run with the dev .env so DATABASE_URL is set:

    uv run --env-file .env pytest tests/integration
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, make_url, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError

from assetpipe.config import PROJECT_ROOT, Settings, get_settings, load_settings
from assetpipe.db.engine import make_engine

# Children before parents, though TRUNCATE ... CASCADE does not strictly need it.
TABLES = (
    "judgements",
    "kit_manifests",
    "assets",
    "cost_events",
    "validation_results",
    "gate_decisions",
    "tasks",
    "part_jobs",
    "jobs",
    "batches",
    "workers",
    "gpu_sessions",
)


def _create_database_if_missing(server_url: URL, name: str) -> None:
    # CREATE DATABASE cannot run inside a transaction, hence AUTOCOMMIT.
    # A short connect timeout: without one, a stopped database hangs the run.
    probe_url = server_url.update_query_dict({"connect_timeout": "3"})
    engine = create_engine(probe_url, isolation_level="AUTOCOMMIT")
    try:
        try:
            conn = engine.connect()
        except OperationalError as exc:
            pytest.fail(
                f"Postgres is not reachable at {server_url.host}:{server_url.port}. "
                f"Is Docker running? Start it with `docker compose up -d`.\n{exc.orig}",
                pytrace=False,
            )
        with conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{name}"'))
    finally:
        engine.dispose()


def _migrate_to_head(url: str) -> None:
    # migrations/env.py reads DATABASE_URL through get_settings(), so point
    # both at the test database while alembic runs, then restore them.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DATABASE_URL", url)
        get_settings.cache_clear()
        command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "head")
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def test_db_url() -> str:
    raw = os.environ.get("DATABASE_URL")
    if not raw:
        pytest.skip("DATABASE_URL is not set; run with `uv run --env-file .env pytest`")

    server_url = make_url(raw)
    test_url = server_url.set(database=f"{server_url.database}_test")
    _create_database_if_missing(server_url, test_url.database)

    rendered = test_url.render_as_string(hide_password=False)
    _migrate_to_head(rendered)
    return rendered


@pytest.fixture(scope="session")
def engine(test_db_url: str) -> Iterator[Engine]:
    eng = make_engine(test_db_url, application_name="pytest")
    yield eng
    eng.dispose()


@pytest.fixture(autouse=True)
def clean_tables(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {', '.join(TABLES)} CASCADE"))


@pytest.fixture
def settings(test_db_url: str, tmp_path: Path) -> Settings:
    """Short real-time leases (3s, beating every 1s), storage in a temp folder."""
    return load_settings(
        {
            "DATABASE_URL": test_db_url,
            "LEASE_SECONDS": "3",
            "HEARTBEAT_SECONDS": "1",
            "SWEEP_SECONDS": "1",
            "STORAGE_DIR": str(tmp_path / "storage"),
            "WORKER_ID": "worker-a",
        }
    )


FIXTURE_NAMES = ("cannon-mobile", "ship-pirate-medium", "tree-park-pine-large")


@pytest.fixture
def fake_fixture_provider(tmp_path: Path):
    """A LocalFixtureProvider over tiny stand-in files (no real GLBs needed)."""
    from assetpipe.providers.fixture import LocalFixtureProvider

    root = tmp_path / "fixtures"
    for name in FIXTURE_NAMES:
        for folder, suffix in (("source", ".glb"), ("images", ".png")):
            path = root / folder / f"{name}{suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{folder} {name}")
    return LocalFixtureProvider(root)


@pytest.fixture
def app(settings: Settings, engine: Engine, fake_fixture_provider):
    from assetpipe.web import create_app

    app = create_app(settings, engine, {"fixture": fake_fixture_provider}, sweep=False)
    app.testing = True
    return app


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def record_decision(engine: Engine):
    """Insert a gate decision directly, with a valid subject unless one is given."""

    def record(
        job_id: UUID,
        *,
        gate: str,
        decision: str,
        part_job_id: UUID | None = None,
        subject: dict | None = None,
        confirmed_mode: str | None = None,
    ) -> None:
        if subject is None:
            subject = (
                {"prompt": "a wooden crate", "candidates": [], "chosen": None}
                if gate == "concept"
                else {"raw_mesh": "tasks/x/1/raw.glb", "raw_tri_count": 12}
            )
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO gate_decisions
                        (job_id, part_job_id, gate, decision, reason, confirmed_mode,
                         decided_by, subject)
                    VALUES (:job_id, :part_job_id, :gate, :decision, :reason, :mode,
                            'user', CAST(:subject AS jsonb))
                    """
                ),
                {
                    "job_id": job_id,
                    "part_job_id": part_job_id,
                    "gate": gate,
                    "decision": decision,
                    "reason": None if decision == "accept" else "test reason",
                    "mode": confirmed_mode,
                    "subject": json.dumps(subject),
                },
            )

    return record


@pytest.fixture
def job_id(engine: Engine) -> UUID:
    with engine.begin() as conn:
        return conn.execute(
            text(
                """
                INSERT INTO jobs (idempotency_key, prompt, profile,
                                  declared_size_meters, provider, seed, requested_mode)
                VALUES (gen_random_uuid()::text, 'a wooden crate', 'prop',
                        0.6, 'fixture', 42, 'single')
                RETURNING id
                """
            )
        ).scalar_one()


@pytest.fixture
def part_job_id(engine: Engine, job_id: UUID) -> UUID:
    with engine.begin() as conn:
        return conn.execute(
            text(
                """
                INSERT INTO part_jobs (job_id, name, source_image_path)
                VALUES (:job_id, 'whole', 'fixtures/images/crate.png')
                RETURNING id
                """
            ),
            {"job_id": job_id},
        ).scalar_one()


@pytest.fixture
def add_results(engine: Engine):
    """Record one judging run (a succeeded task) with the given clause results.

    results: (clause, severity, passed, detail) tuples, or with a fifth item,
    the LOD level judged (0 when left out). Returns the task id.
    """

    def add(
        job_id: UUID,
        part_job_id: UUID,
        results: list[tuple],
        *,
        stage: str = "validate",
        profile: str = "prop",
        contract_version: str | None = None,
    ) -> UUID:
        from assetpipe.contract import CONTRACT_VERSION

        with engine.begin() as conn:
            task_id = conn.execute(
                text(
                    """
                    INSERT INTO tasks (stage, job_id, part_job_id, status, attempts, finished_at)
                    VALUES (:stage, :job_id, :part_job_id, 'succeeded', 1, now())
                    RETURNING id
                    """
                ),
                {"stage": stage, "job_id": job_id, "part_job_id": part_job_id},
            ).scalar_one()
            conn.execute(
                text(
                    """
                    INSERT INTO validation_results
                        (part_job_id, task_id, clause, lod, severity, passed, detail, profile,
                         contract_version)
                    VALUES (:part_job_id, :task_id, :clause, :lod, :severity, :passed,
                            CAST(:detail AS jsonb), :profile, :version)
                    """
                ),
                [
                    {
                        "part_job_id": part_job_id,
                        "task_id": task_id,
                        "clause": clause,
                        "lod": level[0] if level else 0,
                        "severity": severity,
                        "passed": passed,
                        "detail": json.dumps({"profile_fingerprint": "f" * 64, **detail}),
                        "profile": profile,
                        "version": contract_version or CONTRACT_VERSION,
                    }
                    for clause, severity, passed, detail, *level in results
                ],
            )
        return task_id

    return add


@pytest.fixture
def finish_part(engine: Engine):
    """Move a part to a final status. CATALOGED also writes its assets row."""

    def finish(job_id: UUID, part_job_id: UUID, status: str) -> None:
        job_status = {"CATALOGED": "DONE", "QUARANTINED": "FAILED"}.get(status, "IN_PROGRESS")
        stored = f"tasks/{part_job_id}/1"
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE part_jobs SET status = :status, raw_up_axis = '+Y',
                           raw_mesh_path = :raw, raw_tri_count = 197001
                    WHERE id = :id
                    """
                ),
                {"status": status, "raw": f"{stored}/raw.glb", "id": part_job_id},
            )
            conn.execute(
                text("UPDATE jobs SET status = :status, confirmed_mode = 'single' WHERE id = :id"),
                {"status": job_status, "id": job_id},
            )
            if status == "CATALOGED":
                conn.execute(
                    text(
                        """
                        INSERT INTO assets (part_job_id, glb_path, fbx_path, thumbnail_path,
                                            tris_before, tris_after, bytes_before, bytes_after,
                                            output_licence)
                        VALUES (:id, :glb, :fbx, :png, 197001, 19399, 4400000, 301000, 'CC0-1.0')
                        """
                    ),
                    {
                        "id": part_job_id,
                        "glb": f"{stored}/asset.glb",
                        "fbx": f"{stored}/asset.fbx",
                        "png": f"{stored}/turntable.png",
                    },
                )

    return finish
