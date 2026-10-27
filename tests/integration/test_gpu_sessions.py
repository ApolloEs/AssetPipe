"""Renting on demand against Postgres: the claim's provider routing, the demand
query, and gpu_sessions' rules (decision 0007)."""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from assetpipe.gpuhost.sessions import (
    Store,
    close_session,
    fast_path_stats,
    open_session,
    read_demand,
    spent_today,
    start_session,
    update_session,
)
from assetpipe.queue.tasks import NewTask, claim, enqueue, register_worker

LEASE = timedelta(seconds=30)


@pytest.fixture(autouse=True)
def worker(engine: Engine) -> None:
    with engine.begin() as conn:
        register_worker(conn, "w", "host", 1)


def make_job(engine: Engine, provider: str, status: str = "QUEUED") -> UUID:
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


def task(engine: Engine, stage: str, job_id: UUID, part_job_id: UUID | None = None) -> UUID:
    with engine.begin() as conn:
        return enqueue(conn, NewTask(stage, job_id, part_job_id))


def part(engine: Engine, job_id: UUID, status: str = "GENERATING") -> UUID:
    with engine.begin() as conn:
        return conn.execute(
            text("INSERT INTO part_jobs (job_id, name, source_image_path, status) "
                 "VALUES (:j, 'whole', 'x.png', :s) RETURNING id"),
            {"j": job_id, "s": status},
        ).scalar_one()


def claim_as(engine: Engine, **route) -> str | None:
    with engine.begin() as conn:
        lease = claim(conn, "w", LEASE, **route)
    return None if lease is None else lease.stage


GENERAL = {"stages": ["concept", "classify", "mesh", "normalize"], "exclude_providers": ["trellis2"]}
GPU = {"stages": ["concept", "mesh"], "providers": ["trellis2"]}


def test_the_general_worker_leaves_a_gpu_providers_concept_and_mesh_alone(engine: Engine) -> None:
    gpu_job = make_job(engine, "trellis2")
    task(engine, "concept", gpu_job)
    task(engine, "mesh", gpu_job, part(engine, gpu_job))
    task(engine, "classify", gpu_job)  # not a provider stage: anyone may run it
    assert claim_as(engine, **GENERAL) == "classify"
    assert claim_as(engine, **GENERAL) is None


def test_the_gpu_worker_takes_only_a_gpu_providers_tasks(engine: Engine) -> None:
    task(engine, "concept", make_job(engine, "fixture"))
    gpu_job = make_job(engine, "trellis2")
    task(engine, "concept", gpu_job)
    assert claim_as(engine, **GPU) == "concept"
    assert claim_as(engine, **GPU) is None  # the fixture job's concept waits for the general worker
    assert claim_as(engine, **GENERAL) == "concept"


def test_stages_after_mesh_run_on_the_general_worker_whatever_made_the_job(engine: Engine) -> None:
    gpu_job = make_job(engine, "trellis2", "IN_PROGRESS")
    task(engine, "normalize", gpu_job, part(engine, gpu_job, "ASSET_REVIEW"))
    assert claim_as(engine, **GPU) is None
    assert claim_as(engine, **GENERAL) == "normalize"


def test_demand_counts_jobs_waiting_for_the_gpu_and_jobs_at_a_gate(engine: Engine) -> None:
    waiting = make_job(engine, "trellis2")
    task(engine, "concept", waiting)
    task(engine, "classify", waiting)  # one job, however many of its tasks wait
    task(engine, "concept", make_job(engine, "fixture"))  # not GPU work
    make_job(engine, "trellis2", "CONCEPT_REVIEW")  # at the concept gate
    at_asset = make_job(engine, "trellis2", "IN_PROGRESS")
    part(engine, at_asset, "ASSET_REVIEW")
    with engine.connect() as conn:
        demand = read_demand(conn)
    assert (demand.waiting, demand.at_gate) == (1, 2)
    assert demand.oldest_wait is not None and demand.oldest_wait >= timedelta(0)


def test_nothing_waiting_is_no_demand(engine: Engine) -> None:
    with engine.connect() as conn:
        demand = read_demand(conn)
    assert (demand.waiting, demand.at_gate, demand.oldest_wait) == (0, 0, None)


def test_only_one_session_is_open_at_a_time(engine: Engine) -> None:
    with engine.begin() as conn:
        first = start_session(conn, "auto")
    with pytest.raises(IntegrityError), engine.begin() as conn:
        start_session(conn, "run_now")
    with engine.begin() as conn:
        close_session(conn, first, "failed", "every offer tried was gone")
        start_session(conn, "run_now")  # once the first is closed


def test_a_session_moves_through_its_states_and_ends_once(engine: Engine) -> None:
    store = Store(engine)
    session_id = store.start("choose", offer_id=7, gpu_name="RTX 3090")
    store.update(session_id, state="booting", instance_id=58, dph=0.3)
    with engine.begin() as conn:
        conn.execute(text("UPDATE gpu_sessions SET contract_at = requested_at + interval '1.5 seconds' "
                          "WHERE id = :id"), {"id": session_id})
        update_session(conn, session_id, state="ready")
    assert store.open().state == "ready"
    store.busy(session_id)
    store.close(session_id, "ended", "idle for 10 min (GPU_IDLE_MINUTES)", credit_after=7.8)
    assert store.open() is None
    with engine.connect() as conn:
        row = conn.execute(text("SELECT state, ended_at, end_reason, credit_after FROM gpu_sessions")).one()
        stats = fast_path_stats(conn)
    assert row.state == "ended" and row.ended_at is not None and float(row.credit_after) == 7.8
    assert stats["picks"] == 1 and abs(stats["median_seconds"] - 1.5) < 0.01


def test_a_contracted_session_must_name_its_instance(engine: Engine) -> None:
    with pytest.raises(IntegrityError), engine.begin() as conn:
        session_id = start_session(conn, "auto")
        update_session(conn, session_id, state="booting")


def test_todays_spend_is_dph_times_the_time_up(engine: Engine) -> None:
    with engine.begin() as conn:
        session_id = start_session(conn, "auto", state="booting", instance_id=1, dph=0.40)
        conn.execute(text("UPDATE gpu_sessions SET contract_at = greatest(now() - interval '30 minutes', "
                          "date_trunc('day', now())) WHERE id = :id"), {"id": session_id})
        spent = spent_today(conn)
    assert 0 < spent <= 0.20 + 1e-6
    with engine.connect() as conn:
        assert open_session(conn).id == session_id
