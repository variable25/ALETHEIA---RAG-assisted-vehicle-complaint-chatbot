"""Read ingestion runs and ask one to stop (FR-ADM-02, UC-09).

The API role may SELECT from ``ingestion_runs`` and UPDATE only ``cancel_requested_at`` (D-33); the job
itself writes status, progress and the report. The shape of a run is Data's ``report_from_row``, so the API
returns exactly what ``aletheia-ingest --report`` prints. Synchronous: call with ``asyncio.to_thread``.
"""

from __future__ import annotations

import uuid
from typing import Final, Literal

from aletheia_data.ingestion.report import RunReport, report_from_row
from psycopg import sql

from aletheia_api.repositories.chunk_repo import ConnectionFactory, translate_db_errors

# The column order is the one ``report_from_row`` expects.
_COLUMNS: Final = (
    "id, status::text, scope, started_at, finished_at, stage_timings, counts, unmapped_components, "
    "pii_replacements, tokens, cost_eur, error, cancel_requested_at"
)
_LIST = sql.SQL("SELECT " + _COLUMNS + " FROM ingestion_runs ORDER BY started_at DESC LIMIT %(n)s")  # noqa: S608
_GET = sql.SQL("SELECT " + _COLUMNS + " FROM ingestion_runs WHERE id = %(id)s")  # noqa: S608
_RUNNING = sql.SQL("SELECT id FROM ingestion_runs WHERE status = 'running' LIMIT 1")
_NOW = sql.SQL("SELECT now()")
_CANCEL = sql.SQL(
    """UPDATE ingestion_runs SET cancel_requested_at = now()
       WHERE id = %(id)s AND status = 'running' AND cancel_requested_at IS NULL RETURNING id"""
)
_EXISTS = sql.SQL("SELECT 1 FROM ingestion_runs WHERE id = %(id)s")

CancelResult = Literal["requested", "not_running", "missing"]


class IngestionRepository:
    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    def list(self, limit: int = 20) -> list[RunReport]:
        """The newest runs first."""
        with translate_db_errors("ingestion_list"), self._connect() as conn:
            rows = conn.execute(_LIST, {"n": limit}).fetchall()
            now = conn.execute(_NOW).fetchone()
        stamp = now[0] if now else None
        return [report_from_row(row, stamp) for row in rows]

    def get(self, run_id: uuid.UUID) -> RunReport | None:
        with translate_db_errors("ingestion_get"), self._connect() as conn:
            row = conn.execute(_GET, {"id": run_id}).fetchone()
            now = conn.execute(_NOW).fetchone()
        return None if row is None else report_from_row(row, now[0] if now else None)

    def running_id(self) -> uuid.UUID | None:
        with translate_db_errors("ingestion_running"), self._connect() as conn:
            row = conn.execute(_RUNNING).fetchone()
        return None if row is None else row[0]

    def request_cancel(self, run_id: uuid.UUID) -> CancelResult:
        """Set ``cancel_requested_at``. The job stops between batches and finishes the run itself."""
        with translate_db_errors("ingestion_cancel"), self._connect() as conn:
            if conn.execute(_CANCEL, {"id": run_id}).fetchone() is not None:
                return "requested"
            exists = conn.execute(_EXISTS, {"id": run_id}).fetchone()
        return "not_running" if exists else "missing"
