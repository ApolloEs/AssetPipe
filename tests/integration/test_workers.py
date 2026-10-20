"""Worker registration: the rows the dashboard reads to show who is alive."""

from __future__ import annotations

from sqlalchemy import Engine, text

from assetpipe.queue.tasks import register_worker, stop_worker, touch_worker


def worker_row(engine: Engine, worker_id: str):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT hostname, pid, status FROM workers WHERE id = :id"),
            {"id": worker_id},
        ).one()


def test_stop_then_reregister_reactivates_the_same_row(engine: Engine) -> None:
    with engine.begin() as conn:
        register_worker(conn, "worker-a", "host-1", 100)
    with engine.begin() as conn:
        stop_worker(conn, "worker-a")
    assert worker_row(engine, "worker-a").status == "stopped"

    # A restart under the same WORKER_ID upserts rather than failing on the key.
    with engine.begin() as conn:
        register_worker(conn, "worker-a", "host-2", 200)
    assert tuple(worker_row(engine, "worker-a")) == ("host-2", 200, "active")


def _age_last_seen(engine: Engine, worker_id: str) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE workers SET last_seen_at = now() - interval '1 hour' WHERE id = :id"),
            {"id": worker_id},
        )


def _seen_recently(engine: Engine, worker_id: str) -> bool:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT last_seen_at > now() - interval '1 minute' FROM workers WHERE id = :id"),
            {"id": worker_id},
        ).scalar_one()


def test_touch_refreshes_an_active_worker(engine: Engine) -> None:
    with engine.begin() as conn:
        register_worker(conn, "worker-a", "host-1", 100)
    _age_last_seen(engine, "worker-a")

    with engine.begin() as conn:
        touch_worker(conn, "worker-a")
    assert _seen_recently(engine, "worker-a")


def test_touch_leaves_a_stopped_worker_stopped(engine: Engine) -> None:
    # A touch racing a stop must not bring the row back to life.
    with engine.begin() as conn:
        register_worker(conn, "worker-a", "host-1", 100)
        stop_worker(conn, "worker-a")
    _age_last_seen(engine, "worker-a")

    with engine.begin() as conn:
        touch_worker(conn, "worker-a")
    assert worker_row(engine, "worker-a").status == "stopped"
    assert not _seen_recently(engine, "worker-a")
