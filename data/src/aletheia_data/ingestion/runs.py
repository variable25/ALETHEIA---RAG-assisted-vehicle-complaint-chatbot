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


_MERGE_STAGE_SQL = text(
    """
    UPDATE ingestion_runs
    SET stage_timings = jsonb_set(
        stage_timings, ARRAY[CAST(:stage AS text)],
        COALESCE(stage_timings -> CAST(:stage AS text), '{}'::jsonb) || CAST(:p AS jsonb)
    )
    WHERE id = :id
    """
)


def update_stage(
    target: Engine | Connection,
    run_id: UUID,
    stage: str,
    *,
    state: str,
    progress: float | None = None,
    detail: str | None = None,
    seconds: float | None = None,
) -> None:
    """Merge the progress of one stage into ``stage_timings[stage]`` (read by the admin page, FR-ADM-02).

    ``state`` is ``running``, ``done`` or ``failed``; ``progress`` is 0 to 1; values left out keep their
    earlier value.
    """
    payload: dict[str, object] = {"state": state}
    if progress is not None:
        payload["progress"] = round(min(max(progress, 0.0), 1.0), 4)
    if detail is not None:
        payload["detail"] = detail
    if seconds is not None:
        payload["seconds"] = round(seconds, 3)
    with transaction(target) as connection:
        connection.execute(_MERGE_STAGE_SQL, {"stage": stage, "p": json.dumps(payload), "id": run_id})


def record_stage(
    target: Engine | Connection, run_id: UUID, stage: str, seconds: float, **extra: object
) -> None:
    """Mark a stage done with its duration (``extra`` values go into ``detail`` as ``key=value`` text)."""
    detail = ", ".join(f"{key}={value}" for key, value in extra.items()) or None
    update_stage(target, run_id, stage, state="done", progress=1.0, detail=detail, seconds=seconds)


def run_status(target: Engine | Connection, run_id: UUID) -> str | None:
    """Current status text of a run, or ``None`` when the run does not exist."""
    with transaction(target) as connection:
        row = connection.execute(
            text("SELECT status::text FROM ingestion_runs WHERE id = :id"), {"id": run_id}
        ).first()
    return None if row is None else str(row[0])


def request_cancel(target: Engine | Connection, run_id: UUID) -> bool:
    """Ask a running run to stop: sets ``cancel_requested_at`` (what the API does). False if not running.

    The pipeline polls the column between batches, keeps everything loaded so far and finishes the run
    itself: ``partial`` when records were written, ``cancelled`` otherwise (D-33).
    """
    with transaction(target) as connection:
        done = connection.execute(
            text(
                "UPDATE ingestion_runs SET cancel_requested_at = now() "
                "WHERE id = :id AND status = 'running' AND cancel_requested_at IS NULL"
            ),
            {"id": run_id},
        )
    return bool(done.rowcount)


def cancel_requested(target: Engine | Connection, run_id: UUID) -> bool:
    """True when a cancel was requested for the run, or the run is no longer ``running``."""
    with transaction(target) as connection:
        row = connection.execute(
            text(
                "SELECT cancel_requested_at IS NOT NULL OR status <> 'running' "
                "FROM ingestion_runs WHERE id = :id"
            ),
            {"id": run_id},
        ).first()
    return bool(row[0]) if row is not None else False


def finish_run(target: Engine | Connection, run_id: UUID, status: str, error: str | None = None) -> None:
    """Close a running run with ``status`` (success, partial, failed, no_change, cancelled).

    A run that is no longer ``running`` (for example cancelled from outside) keeps the status it has.
    """
    with transaction(target) as connection:
        connection.execute(
            text(
                "UPDATE ingestion_runs SET status = CAST(:status AS run_status), finished_at = now(), "
                "error = :error WHERE id = :id AND status = 'running'"
            ),
            {"status": status, "error": error, "id": run_id},
        )
