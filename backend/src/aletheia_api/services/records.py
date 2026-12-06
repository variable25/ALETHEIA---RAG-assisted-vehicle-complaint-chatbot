"""Record view and filter options (FR-UI-05, FR-UI-06, FR-ING-11). Public, read-only data.

The filter counts change only when data is loaded, so they are cached for 10 minutes per make (the
contract says "cached per ingestion run"; a time limit is the simple, safe form of that).
"""

from __future__ import annotations

import asyncio
import datetime
import threading
import time
from collections.abc import Callable
from typing import Protocol
from urllib.parse import quote

from aletheia_api.api.schemas.records import (
    ComplaintFields,
    ComponentOut,
    Coverage,
    FilterOption,
    FilterOptions,
    Provenance,
    RecallFields,
    RecordOut,
    Vehicle,
)
from aletheia_api.generation.redacted import drop_redacted_sentences
from aletheia_api.generation.refusal import coverage_text
from aletheia_api.repositories.record_repo import CoverageInfo, FilterCount, FilterCounts, RecordDetail

FILTER_TTL_S = 600.0
# The make menu lists only makes with at least this many records. About 100 of the 154 makes are camper
# converters, upfitters and parts brands with one to nine records; they stay searchable, just not listed.
MIN_MAKE_RECORDS = 10
NHTSA_RECALL_URL = "https://www.nhtsa.gov/recalls?nhtsaId="


class RecordData(Protocol):
    def get_record(self, record_id: str) -> RecordDetail | None: ...

    def filter_counts(self, make: str | None = None) -> FilterCounts: ...


class RecordsService:
    def __init__(
        self,
        records: RecordData,
        coverage: Callable[[], CoverageInfo | None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._records = records
        self._coverage = coverage
        self._clock = clock
        self._lock = threading.Lock()
        self._cache: dict[str | None, tuple[float, FilterCounts]] = {}

    async def get(self, record_id: str) -> RecordOut | None:
        detail = await asyncio.to_thread(self._records.get_record, record_id)
        return _record_out(detail) if detail is not None else None

    async def filters(self, make: str | None) -> FilterOptions:
        counts, coverage = await asyncio.gather(
            asyncio.to_thread(self._counts, make), asyncio.to_thread(self._coverage)
        )
        loaded = (
            datetime.datetime.combine(coverage.last_loaded, datetime.time.min, datetime.UTC)
            if coverage is not None and coverage.last_loaded is not None
            else None
        )
        return FilterOptions(
            makes=_options([m for m in counts.makes if m.count >= MIN_MAKE_RECORDS]),
            models=_options(counts.models) if make else None,
            years=_options(counts.years),
            components=_options(counts.components),
            coverage=Coverage(text=coverage_text("en", coverage), last_loaded_at=loaded),
        )

    def _counts(self, make: str | None) -> FilterCounts:
        key = make.strip().upper() if make else None
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and self._clock() - cached[0] < FILTER_TTL_S:
                return cached[1]
        counts = self._records.filter_counts(key)
        with self._lock:
            self._cache[key] = (self._clock(), counts)
            if len(self._cache) > 200:  # makes are few; this only guards against odd input
                self._cache.pop(next(iter(self._cache)))
        return counts


def _options(items: list[FilterCount]) -> list[FilterOption]:
    return [FilterOption(value=i.value, label=i.label, count=i.count) for i in items]


def _record_out(detail: RecordDetail) -> RecordOut:
    fields = {k: drop_redacted_sentences(v) if isinstance(v, str) else v for k, v in detail.fields.items()}
    recall = detail.type == "recall"
    return RecordOut(
        id=detail.id,
        type="recall" if recall else "complaint",
        source_id=detail.source_id,
        title=detail.title,
        vehicle_summary=detail.vehicle_summary,
        vehicles=[Vehicle(make=m, model=mo, model_year=y) for m, mo, y in detail.vehicles],
        components=[ComponentOut(component=c, component_raw=r) for c, r in detail.components],
        body_text=detail.body_text,
        recall=RecallFields.model_validate(fields) if recall else None,
        complaint=None if recall else ComplaintFields.model_validate(fields),
        nhtsa_url=NHTSA_RECALL_URL + quote(detail.source_id, safe="") if recall else None,
        provenance=Provenance(
            source_file=detail.source_file,
            retrieved_at=detail.retrieved_at,
            ingestion_run_id=detail.ingestion_run_id,
        ),
    )
