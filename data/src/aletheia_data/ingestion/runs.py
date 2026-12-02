"""Ingestion run bookkeeping: start, stage timings, finish (``ingestion_runs``, FR-ADM-02, FR-ING-09).

Every function takes an ``Engine`` (each call is its own committed transaction) or an open ``Connection``
(the caller owns the transaction, as the tests do).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID

from sqlalchemy import Connection, Engine, text

from .scope import LoadScope


class RunError(RuntimeError):
    """A run cannot start (another run is active) or cannot continue."""


@contextmanager
def transaction(target: Engine | Connection) -> Iterator[Connection]:
    """A committed transaction on an engine, or the caller's own connection."""
    if isinstance(target, Engine):
        with target.begin() as connection:
            yield connection
    else:
        yield target


def start_run(target: Engine | Connection, scope: LoadScope) -> UUID:
    """Insert a ``running`` run. The database allows only one (``one_running_ingestion``)."""
    with transaction(target) as connection:
        if connection.execute(
            text("SELECT count(*) FROM ingestion_runs WHERE status = 'running'")
        ).scalar_one():
            raise RunError("another ingestion run is still running; wait for it or cancel it first")
        return connection.execute(
            text("INSERT INTO ingestion_runs (scope) VALUES (CAST(:scope AS jsonb)) RETURNING id"),
            {"scope": json.dumps(scope.to_json())},
        ).scalar_one()


def record_stage(
    target: Engine | Connection, run_id: UUID, stage: str, seconds: float, **extra: object
) -> None:
    """Merge ``{stage: {"seconds": s, ...extra}}`` into the run's ``stage_timings``."""
    payload = {stage: {"seconds": round(seconds, 3), **extra}}
    with transaction(target) as connection:
        connection.execute(
            text(
                "UPDATE ingestion_runs SET stage_timings = stage_timings || CAST(:p AS jsonb) WHERE id = :id"
            ),
            {"p": json.dumps(payload), "id": run_id},
        )


def finish_run(target: Engine | Connection, run_id: UUID, status: str, error: str | None = None) -> None:
    """Close a run with ``status`` (success, partial, failed, no_change, cancelled)."""
    with transaction(target) as connection:
        connection.execute(
            text(
                "UPDATE ingestion_runs SET status = CAST(:status AS run_status), finished_at = now(), "
                "error = :error WHERE id = :id"
            ),
            {"status": status, "error": error, "id": run_id},
        )
