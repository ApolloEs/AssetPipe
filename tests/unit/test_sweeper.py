"""run_sweep must survive an unreachable database: it runs inside long-lived
processes, and a failed sweep is retried on the next run."""

from __future__ import annotations

from sqlalchemy import create_engine

from assetpipe.queue.sweeper import run_sweep


def test_unreachable_database_is_logged_not_raised(caplog) -> None:
    # Port 1 refuses connections immediately; nothing is listening there.
    dead = create_engine("postgresql+psycopg://u:p@127.0.0.1:1/db?connect_timeout=1")
    try:
        assert run_sweep(dead) == 0
    finally:
        dead.dispose()
    assert "lease sweep failed" in caplog.text
