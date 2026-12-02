"""Record details for the sources of an answer (FR-GEN-01, FR-GEN-02; SELECT only, NFR-SEC-03)."""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field

from psycopg import sql

from aletheia_api.repositories.chunk_repo import ConnectionFactory, translate_db_errors

_INFO = sql.SQL(
    """SELECT r.id, r.type::text, r.source_id, r.title, r.vehicle_summary,
       coalesce(r.report_date, r.complaint_date, r.incident_date) AS date,
       coalesce((SELECT array_agg(DISTINCT v.make_display) FROM record_vehicles v
                 WHERE v.record_id = r.id), '{}') AS makes,
       coalesce((SELECT array_agg(DISTINCT v.model_display) FROM record_vehicles v
                 WHERE v.record_id = r.id), '{}') AS models,
       coalesce((SELECT array_agg(DISTINCT v.model_year ORDER BY v.model_year) FROM record_vehicles v
                 WHERE v.record_id = r.id), '{}') AS years,
       coalesce((SELECT array_agg(DISTINCT c.component) FROM record_components c
                 WHERE c.record_id = r.id), '{}') AS components
FROM records r WHERE r.id = ANY(%(ids)s::text[])"""
)


_COVERAGE = sql.SQL(
    """SELECT (SELECT min(model_year) FROM record_vehicles),
       (SELECT max(model_year) FROM record_vehicles),
       (SELECT max(finished_at) FROM ingestion_runs WHERE status IN ('success', 'partial'))"""
)


@dataclass(frozen=True, slots=True)
class CoverageInfo:
    """What the loaded data covers (FR-ING-04): model years and when it was last loaded."""

    year_min: int | None
    year_max: int | None
    last_loaded: datetime.date | None


@dataclass(frozen=True, slots=True)
class RecordInfo:
    """What the prompt and the source cards show about one record."""

    record_id: str
    type: str  # "recall" | "complaint"
    source_id: str
    title: str
    vehicle_summary: str
    date: datetime.date | None = None
    makes: list[str] = field(default_factory=list[str])
    models: list[str] = field(default_factory=list[str])
    years: list[int] = field(default_factory=list[int])
    components: list[str] = field(default_factory=list[str])


class RecordRepository:
    """Read-only record lookups. Synchronous: call with ``asyncio.to_thread``."""

    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    def get_infos(self, record_ids: list[str]) -> dict[str, RecordInfo]:
        """Details of the records that exist, by record ID. Unknown IDs are simply absent."""
        if not record_ids:
            return {}
        with translate_db_errors("get_infos"), self._connect() as conn:
            rows = conn.execute(_INFO, {"ids": list(dict.fromkeys(record_ids))}).fetchall()
        return {
            row[0]: RecordInfo(
                record_id=row[0],
                type=row[1],
                source_id=row[2],
                title=row[3],
                vehicle_summary=row[4],
                date=row[5],
                makes=list(row[6]),
                models=list(row[7]),
                years=[int(y) for y in row[8]],
                components=list(row[9]),
            )
            for row in rows
        }

    def get_coverage(self) -> CoverageInfo:
        """Model-year range of the loaded records and the date of the last successful load."""
        with translate_db_errors("get_coverage"), self._connect() as conn:
            row = conn.execute(_COVERAGE).fetchone()
        if row is None:
            return CoverageInfo(None, None, None)
        loaded = row[2]
        return CoverageInfo(
            year_min=int(row[0]) if row[0] is not None else None,
            year_max=int(row[1]) if row[1] is not None else None,
            last_loaded=loaded.date() if loaded is not None else None,
        )
