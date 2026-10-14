"""Is the database at the schema this code was written for?

A process started against an un-migrated database fails much later, with
"column does not exist" deep inside some query. Checking the Alembic revision
at startup turns that into one clear message before any work is claimed.
"""

from __future__ import annotations

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, inspect, text

from assetpipe.config import PROJECT_ROOT


class SchemaOutOfDate(RuntimeError):
    """The database's migration revision is not the one this code expects."""


def expected_revision() -> str:
    """The newest migration in migrations/versions."""
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    return ScriptDirectory.from_config(config).get_current_head()


def current_revision(engine: Engine) -> str | None:
    """The revision the database is at, or None if it was never migrated."""
    with engine.connect() as conn:
        if not inspect(conn).has_table("alembic_version"):
            return None
        return conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()


def check_schema(engine: Engine) -> None:
    expected = expected_revision()
    current = current_revision(engine)
    if current != expected:
        raise SchemaOutOfDate(
            f"the database is at {current or 'no migrations'}, this code expects "
            f"{expected}: run `uv run --env-file .env alembic upgrade head`"
        )
