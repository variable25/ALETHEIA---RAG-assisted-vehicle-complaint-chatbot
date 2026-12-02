"""Database access for the `raw_files` table (FR-ING-01, db-schema.md section 3).

Only parameterised SQL (SQLAlchemy Core). The store works with either an `Engine` (every call runs in its
own committed transaction) or an open `Connection` (the caller owns the transaction, which is what the
tests use to roll everything back).

"Last successful download" (decision): a `raw_files` row belongs to an ingestion run, and the run decides
whether the file was actually processed. Only rows of runs with status `success` or `no_change` count as
the baseline for the unchanged-checksum rule. Rows of `running`, `failed` and `cancelled` runs never count,
and neither do `partial` runs: a partial run stopped before every record was embedded, so a re-run with the
same files must continue the load instead of reporting "no change". The statuses are a parameter
(`counted_statuses`) so the rule can be changed in one place.
"""

import os
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from sqlalchemy import Connection, Engine, bindparam, create_engine, text
from sqlalchemy.engine import URL

from aletheia_data.ingestion.download import DownloadedFile

DEFAULT_COUNTED_STATUSES: tuple[str, ...] = ("success", "no_change")

_LAST_SUCCESS_SQL = text(
    """
    SELECT rf.run_id, rf.local_path, rf.sha256, rf.size_bytes, rf.downloaded_at
    FROM raw_files rf
    JOIN ingestion_runs r ON r.id = rf.run_id
    WHERE rf.source_url = :source_url
      AND CAST(r.status AS text) IN :statuses
    ORDER BY rf.downloaded_at DESC, rf.id
    LIMIT 1
    """
).bindparams(bindparam("statuses", expanding=True))

_INSERT_SQL = text(
    """
    INSERT INTO raw_files (run_id, source_url, local_path, sha256, size_bytes, downloaded_at)
    VALUES (:run_id, :source_url, :local_path, :sha256, :size_bytes, :downloaded_at)
    """
)


@dataclass(frozen=True, slots=True)
class StoredRawFile:
    """One row of `raw_files`."""

    run_id: uuid.UUID
    local_path: str
    sha256: str
    size_bytes: int
    downloaded_at: datetime


def engine_from_env(role: Literal["owner", "ingest"] = "owner") -> Engine:
    """Build an engine from the POSTGRES_* variables (psycopg 3 driver).

    `role="ingest"` connects as `aletheia_ingest` with ALETHEIA_INGEST_DB_PASSWORD, which is how the
    production job runs. `role="owner"` uses POSTGRES_USER / POSTGRES_PASSWORD (development and tests).
    """

    def require(name: str) -> str:
        value = os.environ.get(name)
        if not value:
            raise RuntimeError(f"Environment variable {name} is required but is not set.")
        return value

    if role == "ingest":
        username, password = "aletheia_ingest", require("ALETHEIA_INGEST_DB_PASSWORD")
    else:
        username, password = require("POSTGRES_USER"), require("POSTGRES_PASSWORD")
    url = URL.create(
        drivername="postgresql+psycopg",
        username=username,
        password=password,
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        database=require("POSTGRES_DB"),
    )
    return create_engine(url, pool_pre_ping=True)


class RawFileStore:
    """Reads and writes `raw_files`."""

    def __init__(
        self,
        bind: Engine | Connection,
        *,
        counted_statuses: Sequence[str] = DEFAULT_COUNTED_STATUSES,
    ) -> None:
        if not counted_statuses:
            raise ValueError("counted_statuses must not be empty")
        self._bind = bind
        self._statuses = tuple(counted_statuses)

    @contextmanager
    def _connection(self) -> Iterator[Connection]:
        if isinstance(self._bind, Engine):
            with self._bind.begin() as connection:  # commits on success, rolls back on error
                yield connection
        else:
            yield self._bind  # the caller owns the transaction

    def last_success(self, source_url: str) -> StoredRawFile | None:
        """The newest raw file of `source_url` that belongs to a successfully processed run."""
        with self._connection() as connection:
            row = connection.execute(
                _LAST_SUCCESS_SQL, {"source_url": source_url, "statuses": list(self._statuses)}
            ).fetchone()
        if row is None:
            return None
        return StoredRawFile(
            run_id=row.run_id,
            local_path=row.local_path,
            sha256=str(row.sha256),
            size_bytes=row.size_bytes,
            downloaded_at=row.downloaded_at,
        )

    def last_checksum(self, source_url: str) -> str | None:
        """SHA-256 of the last successful download of `source_url`, or None if there is none."""
        found = self.last_success(source_url)
        return None if found is None else found.sha256

    def record(self, run_id: uuid.UUID | str, file: DownloadedFile) -> None:
        """Store URL, path, checksum, size and timestamp of one downloaded file for `run_id`."""
        self.record_many(run_id, [file])

    def record_many(self, run_id: uuid.UUID | str, files: Sequence[DownloadedFile]) -> None:
        """Store several files in one transaction (all or none)."""
        run = run_id if isinstance(run_id, uuid.UUID) else uuid.UUID(str(run_id))
        rows = [
            {
                "run_id": run,
                "source_url": file.source_url,
                "local_path": Path(file.local_path).as_posix(),
                "sha256": file.sha256,
                "size_bytes": file.size_bytes,
                "downloaded_at": file.downloaded_at,
            }
            for file in files
        ]
        if not rows:
            return
        with self._connection() as connection:
            connection.execute(_INSERT_SQL, rows)
