"""Worker registration: the rows the dashboard reads to show who is alive."""

from __future__ import annotations

from sqlalchemy import Engine, text

from assetpipe.queue.tasks import register_worker, stop_worker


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
