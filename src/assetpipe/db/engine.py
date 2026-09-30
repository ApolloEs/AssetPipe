"""Database Engine - One connection per process

All database access uses SQLAlchemy Core

    with get_engine().begin() as conn:
        conn.execute(text("SELECT ...), {"id": job_id})

`begin()` opens a transaction that commits when the block exits normally
and rolls back if it raises
"""

from __future__ import annotations
from functools import lru_cache
from sqlalchemy import Engine, create_engine
from assetpipe.config import get_settings

def make_engine(url: str, *, application_name: str | None = None) -> Engine:
    """Build an engine. Tests call this directly with the test database URL"""
    connect_args: dict[str, str] = {}
    if application_name:
        # Shown in pg_stat_activity, so a locked row can be traced back to its worker
        connect_args["application_name"] = application_name

    return create_engine(
        url,
        # Test each pooled connection before use so a pstgrs restart costs one reconnect instead of a failed querry
        pool_pre_ping=True,
        connect_args=connect_args,
    )

@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """The engine for this process, built on first use from settings"""
    settings = get_settings()
    return make_engine(settings.database_url, application_name=settings.worker_id)
