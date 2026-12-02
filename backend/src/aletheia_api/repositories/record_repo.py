"""Record details for the sources of an answer (FR-GEN-01, FR-GEN-02; SELECT only, NFR-SEC-03)."""

from __future__ import annotations

import datetime
import uuid
from dataclasses import dataclass, field
from typing import Any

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


_RECORD = sql.SQL(
    """SELECT id, type::text, source_id, title, vehicle_summary, body_text, report_date, manufacturer,
              defect_summary, consequence, remedy, potentially_affected, incident_date, complaint_date,
              narrative, crash, fire, injuries, deaths, source_file, retrieved_at, last_ingestion_run_id
       FROM records WHERE id = %(id)s"""
)
_VEHICLES = sql.SQL(
    """SELECT make_display, model_display, model_year FROM record_vehicles
       WHERE record_id = %(id)s ORDER BY model_year, make_display, model_display"""
)
_COMPONENTS = sql.SQL(
    """SELECT component, component_raw FROM record_components WHERE record_id = %(id)s
       ORDER BY component, component_raw"""
)
_MAKES = sql.SQL(
    """SELECT make, max(make_display), count(DISTINCT record_id) FROM record_vehicles
       GROUP BY make ORDER BY make"""
)
_MODELS = sql.SQL(
    """SELECT model, max(model_display), count(DISTINCT record_id) FROM record_vehicles
       WHERE make = %(make)s GROUP BY model ORDER BY model"""
)
_YEARS = sql.SQL(
    """SELECT model_year, count(DISTINCT record_id) FROM record_vehicles
       WHERE %(make)s::text IS NULL OR make = %(make)s::text GROUP BY model_year ORDER BY model_year"""
)
_COMPONENT_COUNTS = sql.SQL(
    """SELECT c.component, count(DISTINCT c.record_id) FROM record_components c
       WHERE %(make)s::text IS NULL
          OR EXISTS (SELECT 1 FROM record_vehicles v
                     WHERE v.record_id = c.record_id AND v.make = %(make)s::text)
       GROUP BY c.component ORDER BY c.component"""
)


@dataclass(frozen=True, slots=True)
class RecordDetail:
    """A full record with its vehicles, components and provenance (FR-UI-05, FR-ING-11)."""

    id: str
    type: str
    source_id: str
    title: str
    vehicle_summary: str
    body_text: str
    vehicles: list[tuple[str, str, int]]
    components: list[tuple[str, str]]
    fields: dict[str, Any]  # the recall-only and complaint-only columns, by column name
    source_file: str
    retrieved_at: datetime.datetime
    ingestion_run_id: uuid.UUID | None


@dataclass(frozen=True, slots=True)
class FilterCount:
    value: str
    label: str
    count: int


@dataclass(frozen=True, slots=True)
class FilterCounts:
    makes: list[FilterCount]
    models: list[FilterCount]
    years: list[FilterCount]
    components: list[FilterCount]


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

    def get_record(self, record_id: str) -> RecordDetail | None:
        """One full record (``None`` when it does not exist)."""
        params = {"id": record_id}
        with translate_db_errors("get_record"), self._connect() as conn:
            row = conn.execute(_RECORD, params).fetchone()
            if row is None:
                return None
            vehicles = conn.execute(_VEHICLES, params).fetchall()
            components = conn.execute(_COMPONENTS, params).fetchall()
        names = (
            "report_date manufacturer defect_summary consequence remedy potentially_affected incident_date "
            "complaint_date narrative crash fire injuries deaths"
        ).split()
        return RecordDetail(
            id=row[0],
            type=row[1],
            source_id=row[2],
            title=row[3],
            vehicle_summary=row[4],
            body_text=row[5],
            vehicles=[(v[0], v[1], int(v[2])) for v in vehicles],
            components=[(c[0], c[1]) for c in components],
            fields=dict(zip(names, row[6:19], strict=True)),
            source_file=row[19],
            retrieved_at=row[20],
            ingestion_run_id=row[21],
        )

    def filter_counts(self, make: str | None = None) -> FilterCounts:
        """Options of the filter menu with record counts; models only when ``make`` is given (FR-UI-06)."""
        params = {"make": make.strip().upper() if make else None}
        with translate_db_errors("filter_counts"), self._connect() as conn:
            makes = conn.execute(_MAKES).fetchall()
            models = conn.execute(_MODELS, params).fetchall() if params["make"] else []
            years = conn.execute(_YEARS, params).fetchall()
            components = conn.execute(_COMPONENT_COUNTS, params).fetchall()
        return FilterCounts(
            makes=[FilterCount(r[0], r[1], int(r[2])) for r in makes],
            models=[FilterCount(r[0], r[1], int(r[2])) for r in models],
            years=[FilterCount(str(r[0]), str(r[0]), int(r[1])) for r in years],
            components=[FilterCount(r[0], r[0], int(r[1])) for r in components],
        )
