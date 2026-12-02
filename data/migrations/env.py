"""Alembic environment for Aletheia.

The connection URL is built from the POSTGRES_* environment variables (psycopg 3 driver), so no
credentials are stored in alembic.ini or in the repository. Migrations are hand-written SQL, so there
is no model metadata and no autogenerate.
"""

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import URL

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Environment variable {name} is required to run migrations but is not set.")
    return value


def database_url() -> URL:
    """Build the connection URL as an object, so the password never needs manual URL escaping."""
    return URL.create(
        drivername="postgresql+psycopg",
        username=_require("POSTGRES_USER"),
        password=_require("POSTGRES_PASSWORD"),
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        database=_require("POSTGRES_DB"),
    )


def run_migrations_offline() -> None:
    raise RuntimeError(
        "Offline mode is not supported: revision 0001_initial sets role passwords "
        "through the live connection."
    )


def run_migrations_online() -> None:
    engine = create_engine(database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=None)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
