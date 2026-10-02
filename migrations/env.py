"""Alembic Environment

The database URL comes from assetpipe.config, never from alembic.ini,
so the connection string exists in exactly one place, the environment

Migrations are written by hand because the app uses SQLAlchemy Core,
not ORM models so ther is no meta-data to diff against
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from assetpipe.config import get_settings

config = context.config

if config.config_file_name is not None:
    # Keep the app's loggers alive when migrations run in-process (tests, startup)
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = None

def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of executing it (alembic upgrade head --sql)"""
    context.configure(
        url=get_settings().database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Connect to the database and apply migrations."""
    # NullPool: a migration run is one short lived process, poling buys nothing
    engine = create_engine(get_settings().database_url, poolclass=pool.NullPool)

    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)

        with context.begin_transaction():
            context.run_migrations()



if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()