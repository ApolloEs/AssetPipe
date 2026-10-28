"""Costs against a real Postgres: dollars written with GPU events, and a session
shared among its jobs so that they add up to what it was charged."""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text

from assetpipe.config import PROJECT_ROOT, get_settings
from assetpipe.costs.gpu import record_gpu_seconds
from assetpipe.costs.report import job_costs, session_costs


def new_job(engine: Engine, provider: str = "trellis2", prompt: str = "a teapot") -> UUID:
    with engine.begin() as conn:
        return conn.execute(
            text(
                """
                INSERT INTO jobs (idempotency_key, prompt, profile, declared_size_meters, provider, seed, requested_mode)
                VALUES (gen_random_uuid()::text, :prompt, 'prop', 0.3, :provider, 1, 'single') RETURNING id
                """
            ),
            {"prompt": prompt, "provider": provider},
        ).scalar_one()


def new_part(engine: Engine, job_id: UUID) -> UUID:
    with engine.begin() as conn:
        return conn.execute(
            text("INSERT INTO part_jobs (job_id, name, source_image_path) VALUES (:id, 'whole', 'c.png') RETURNING id"),
            {"id": job_id},
        ).scalar_one()


def new_task(engine: Engine, job_id: UUID, stage: str, part_job_id: UUID | None = None) -> UUID:
    with engine.begin() as conn:
        return conn.execute(
            text(
                """
                INSERT INTO tasks (stage, job_id, part_job_id, status, attempts, finished_at)
                VALUES (:stage, :job, :part, 'succeeded', 1, now()) RETURNING id
                """
            ),
            {"stage": stage, "job": job_id, "part": part_job_id},
        ).scalar_one()


def new_session(engine: Engine, *, state: str = "ready", dph: float = 0.36,
                credit_before: float | None = None, credit_after: float | None = None,
                hours: float = 1.0) -> UUID:
    ended = state in ("ended", "failed")
    with engine.begin() as conn:
        return conn.execute(
            text(
                """
                INSERT INTO gpu_sessions (state, started_by, instance_id, gpu_name, dph, credit_before,
                                          credit_after, requested_at, contract_at, ready_at, ended_at)
                VALUES (:state, 'auto', 1, 'RTX A6000', :dph, :before, :after,
                        now() - :up, now() - :up, now() - :up,
                        CASE WHEN :ended THEN now() END)
                RETURNING id
                """
            ),
            {"state": state, "dph": dph, "before": credit_before, "after": credit_after,
             "up": timedelta(hours=hours), "ended": ended},
        ).scalar_one()


def gpu_events(engine: Engine, job_id: UUID) -> list:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT gpu_session_id, quantity, cost_usd, detail FROM cost_events "
                 "WHERE job_id = :id AND kind = 'gpu_seconds'"),
            {"id": job_id},
        ).all()


def record(engine: Engine, job_id: UUID, seconds: float, provider: str = "trellis2", **ids) -> None:
    with engine.begin() as conn:
        record_gpu_seconds(conn, job_id=job_id, task_id=ids.get("task_id"), provider=provider,
                           seconds=seconds, part_job_id=ids.get("part_job_id"))


def test_gpu_time_on_the_open_session_is_priced_at_its_rate(engine: Engine) -> None:
    session_id = new_session(engine, dph=0.36)
    job = new_job(engine)
    record(engine, job, 100)
    [event] = gpu_events(engine, job)
    assert event.gpu_session_id == session_id
    assert float(event.cost_usd) == pytest.approx(0.01)  # 100 s at $0.36/h
    assert float(event.detail["dph"]) == pytest.approx(0.36)


def test_gpu_time_with_no_open_session_is_unpriced(engine: Engine) -> None:
    new_session(engine, state="ended", credit_before=7, credit_after=6.9)
    job = new_job(engine)
    record(engine, job, 100)
    [event] = gpu_events(engine, job)
    assert (event.gpu_session_id, event.cost_usd, event.detail) == (None, None, None)


def test_the_fixture_runs_here_and_costs_nothing(engine: Engine) -> None:
    new_session(engine)
    job = new_job(engine, provider="fixture")
    record(engine, job, 0, provider="fixture")
    [event] = gpu_events(engine, job)
    assert (event.gpu_session_id, float(event.cost_usd)) == (None, 0)


def test_a_session_s_jobs_add_up_to_what_vast_ai_charged(engine: Engine, finish_part) -> None:
    session_id = new_session(engine, dph=0.36)
    first, second = new_job(engine, prompt="a teapot"), new_job(engine, prompt="a lamp")
    parts = {}
    for job, seconds in ((first, 300), (second, 100)):
        parts[job] = new_part(engine, job)
        record(engine, job, seconds / 2, task_id=new_task(engine, job, "concept"))
        record(engine, job, seconds / 2, task_id=new_task(engine, job, "mesh", parts[job]), part_job_id=parts[job])
        finish_part(job, parts[job], "CATALOGED")
    with engine.begin() as conn:  # it ends: vast.ai took $0.45 for the hour
        conn.execute(text("UPDATE gpu_sessions SET state = 'ended', ended_at = now(), "
                          "credit_before = 7.00, credit_after = 6.55 WHERE id = :id"), {"id": session_id})

    with engine.connect() as conn:
        [session] = session_costs(conn, [session_id])
        costs = job_costs(conn, [first, second])
    assert session.charged == pytest.approx(0.45)
    assert session.direct == pytest.approx(400 * 0.36 / 3600)
    assert session.jobs == 2
    assert costs[first].total.total + costs[second].total.total == pytest.approx(0.45)
    assert costs[first].total.total == pytest.approx(3 * costs[second].total.total)  # 300 s against 100
    # Single mode: the one asset carries the whole job
    assert costs[first].assets[parts[first]].total == pytest.approx(costs[first].total.total)
    assert costs[first].total.known


def test_the_pages_show_each_asset_s_cost_and_the_session(
    engine: Engine, client, finish_part,
) -> None:
    session_id = new_session(engine, state="ended", credit_before=7.00, credit_after=6.55)
    job = new_job(engine)
    part = new_part(engine, job)
    with engine.begin() as conn:
        conn.execute(
            text("INSERT INTO cost_events (job_id, part_job_id, provider, kind, quantity, cost_usd, gpu_session_id) "
                 "VALUES (:job, :part, 'trellis2', 'gpu_seconds', 100, 0.01, :s)"),
            {"job": job, "part": part, "s": session_id},
        )
    finish_part(job, part, "CATALOGED")

    page = client.get(f"/jobs/{job}").get_data(as_text=True)
    assert page.count("$0.45") >= 2  # the job, its asset (and the session's charge)
    assert f"#session-{session_id}" in page
    assert "$0.45" in client.get("/catalog").get_data(as_text=True)
    dashboard = client.get("/dashboard").get_data(as_text=True)
    assert f'id="session-{session_id}"' in dashboard
    assert "$0.44" in dashboard  # overhead: 0.45 charged - 0.01 of the job's own time


def test_images_drawn_before_their_time_was_recorded_are_partial(engine: Engine) -> None:
    job = new_job(engine)
    task = new_task(engine, job, "concept")
    with engine.begin() as conn:
        conn.execute(
            text("INSERT INTO cost_events (job_id, task_id, provider, kind, quantity) "
                 "VALUES (:job, :task, 'trellis2', 'image_generation', 4)"),
            {"job": job, "task": task},
        )
    with engine.connect() as conn:
        cost = job_costs(conn, [job])[job].total
    assert cost.partial and not cost.known


def _migrate(url: str, target: str, downgrade: bool = False) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DATABASE_URL", url)
        get_settings.cache_clear()
        config = Config(str(PROJECT_ROOT / "alembic.ini"))
        (command.downgrade if downgrade else command.upgrade)(config, target)
    get_settings.cache_clear()


def test_migration_0010_prices_the_mesh_time_already_recorded(engine: Engine, test_db_url: str) -> None:
    _migrate(test_db_url, "0009", downgrade=True)
    try:
        session_id = new_session(engine, state="ended", dph=0.36, credit_before=7, credit_after=6.8)
        gpu_job, fixture_job, earlier_job = new_job(engine), new_job(engine, provider="fixture"), new_job(engine)
        with engine.begin() as conn:
            for job, provider, seconds, when in (
                (gpu_job, "trellis2", 360, "now() - interval '1 minute'"),
                (fixture_job, "fixture", 0, "now() - interval '1 minute'"),
                (earlier_job, "trellis2", 90, "now() - interval '1 day'"),   # before the session
            ):
                conn.execute(
                    text(f"INSERT INTO cost_events (job_id, provider, kind, quantity, created_at) "
                         f"VALUES (:job, :provider, 'gpu_seconds', :seconds, {when})"),
                    {"job": job, "provider": provider, "seconds": seconds},
                )
    finally:
        _migrate(test_db_url, "head")

    [priced] = gpu_events(engine, gpu_job)
    assert priced.gpu_session_id == session_id and float(priced.cost_usd) == pytest.approx(0.036)
    [free] = gpu_events(engine, fixture_job)
    assert (free.gpu_session_id, float(free.cost_usd)) == (None, 0)
    [unknown] = gpu_events(engine, earlier_job)
    assert (unknown.gpu_session_id, unknown.cost_usd) == (None, None)


def test_only_the_latest_session_settles_and_only_for_a_while(engine: Engine) -> None:
    from assetpipe.gpuhost.sessions import settling_session

    window = timedelta(minutes=30)
    older = new_session(engine, state="ended", credit_before=8, credit_after=7.9)
    latest = new_session(engine, state="ended", credit_before=7.9, credit_after=7.8)
    with engine.connect() as conn:
        assert settling_session(conn, window).id == latest
    with engine.begin() as conn:
        conn.execute(text("UPDATE gpu_sessions SET ended_at = now() - interval '31 minutes', "
                          "requested_at = now() - interval '2 hours' WHERE id = :id"), {"id": latest})
        conn.execute(text("UPDATE gpu_sessions SET requested_at = now() - interval '3 hours' WHERE id = :id"),
                     {"id": older})
    with engine.connect() as conn:
        assert settling_session(conn, window) is None
