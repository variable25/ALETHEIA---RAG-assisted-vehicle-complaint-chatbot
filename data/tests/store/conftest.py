"""Database fixtures for the record-store tests.

They need PostgreSQL with migrations at head (never migrated here). POSTGRES_* variables come from the
environment or the `.env` file in the repository root. Each test runs in a transaction that is rolled back.
The tests are skipped with a reason when the database is not reachable or the schema is missing.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from aletheia_data.ingestion.rawstore import engine_from_env
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import DBAPIError, SQLAlchemyError

REPO_ROOT = Path(__file__).resolve().parents[3]


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("\"'")
    return values


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    with pytest.MonkeyPatch.context() as patch:
        for key, value in _read_dotenv(REPO_ROOT / ".env").items():
            if key not in os.environ:
                patch.setenv(key, value)
        missing = [n for n in ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD") if not os.environ.get(n)]
        if missing:
            pytest.skip(f"database environment not configured: {', '.join(missing)}")
        engine = engine_from_env()
        try:
            with engine.connect() as probe:
                present = probe.execute(text("SELECT to_regclass('public.chunks') IS NOT NULL")).scalar_one()
        except (DBAPIError, SQLAlchemyError) as exc:
            engine.dispose()
            pytest.skip(f"PostgreSQL not reachable: {exc}")
        if not present:
            engine.dispose()
            pytest.skip("schema not found: run `alembic upgrade head` first")
        yield engine
        engine.dispose()


_EMPTY_TABLES = (
    "records, record_vehicles, record_components, chunks, embeddings, "
    "ingestion_runs, raw_files, rejected_rows"
)


@pytest.fixture
def conn(engine: Engine) -> Iterator[Connection]:
    """A connection in a transaction that is always rolled back, with the load tables emptied inside it.

    The development database may hold a real load, and these tests count rows and reuse real record IDs, so
    each test starts from empty tables. ``TRUNCATE`` is transactional in PostgreSQL: the rollback at the end
    brings every row back. It takes a short exclusive lock; when a real ingestion run holds the tables the
    test is skipped instead of waiting.
    """
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            connection.exec_driver_sql("SET LOCAL lock_timeout = '3s'")
            try:
                connection.exec_driver_sql(f"TRUNCATE {_EMPTY_TABLES} CASCADE")
            except (DBAPIError, SQLAlchemyError) as exc:
                pytest.skip(f"the load tables are in use (a real run?): {type(exc).__name__}")
            connection.exec_driver_sql("SET LOCAL lock_timeout = 0")
            yield connection
        finally:
            transaction.rollback()


@pytest.fixture
def run_id(conn: Connection) -> uuid.UUID:
    """An ingestion run row (status success, so it never blocks the one-running-run index)."""
    return conn.execute(
        text(
            "INSERT INTO ingestion_runs (scope, status, finished_at) "
            "VALUES ('{}', 'success', now()) RETURNING id"
        )
    ).scalar_one()
