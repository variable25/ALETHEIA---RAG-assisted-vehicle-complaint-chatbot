"""Idempotent upsert of records, their children and chunks (FR-ING-05, db-schema.md section 3).

Works with an ``Engine`` (every batch in its own committed transaction) or an open ``Connection`` (the caller
owns the transaction, as the tests do). Only parameterised SQL.

Rules, per record, keyed by the record ID (``type:source_id``):

* **New** record: insert the record, its vehicles and components, and its chunks.
* **Unchanged** (same ``content_hash``): the text is not touched and nothing is re-chunked, but the vehicle
  and component rows are rewritten (display spellings and component mapping can change without a text
  change) and the provenance columns (``source_file``, ``retrieved_at``, ``last_ingestion_run_id``) move to
  this run. If the record has no chunks for this strategy (an earlier run stopped early), they are created.
* **Changed** hash: update the record, delete all its chunks (their embeddings go with them), rewrite the
  children and create new chunks. The old chunk IDs no longer exist (FR-ING-05 criterion 2).

Running the same load twice therefore leaves the same records, children, chunks and embeddings (criterion 1).
Records are handled in batches so a 190k-record load needs a handful of statements per batch, not per record.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import Connection, Engine, bindparam, text

from aletheia_data.domain.chunks import Chunk
from aletheia_data.domain.records import Complaint, Recall, Record

from .chunking import DEFAULT_V1, ChunkingStrategy, TokenCounter, chunk_record, count_tokens

DEFAULT_BATCH_SIZE = 500

_EXISTING_SQL = text("SELECT id, content_hash FROM records WHERE id IN :ids").bindparams(
    bindparam("ids", expanding=True)
)

_WITH_CHUNKS_SQL = text(
    "SELECT DISTINCT record_id FROM chunks WHERE record_id IN :ids AND chunking_strategy = :strategy"
).bindparams(bindparam("ids", expanding=True))

_INSERT_RECORD_SQL = text(
    """
    INSERT INTO records (
        id, type, source_id, title, vehicle_summary, body_text, content_hash,
        report_date, manufacturer, defect_summary, consequence, remedy, potentially_affected,
        incident_date, complaint_date, narrative, crash, fire, injuries, deaths,
        source_file, retrieved_at, last_ingestion_run_id
    ) VALUES (
        :id, CAST(:type AS record_type), :source_id, :title, :vehicle_summary, :body_text, :content_hash,
        :report_date, :manufacturer, :defect_summary, :consequence, :remedy, :potentially_affected,
        :incident_date, :complaint_date, :narrative, :crash, :fire, :injuries, :deaths,
        :source_file, :retrieved_at, :run_id
    )
    """
)

_UPDATE_RECORD_SQL = text(
    """
    UPDATE records SET
        title = :title, vehicle_summary = :vehicle_summary, body_text = :body_text,
        content_hash = :content_hash, report_date = :report_date, manufacturer = :manufacturer,
        defect_summary = :defect_summary, consequence = :consequence, remedy = :remedy,
        potentially_affected = :potentially_affected, incident_date = :incident_date,
        complaint_date = :complaint_date, narrative = :narrative, crash = :crash, fire = :fire,
        injuries = :injuries, deaths = :deaths, source_file = :source_file,
        retrieved_at = :retrieved_at, last_ingestion_run_id = :run_id, updated_at = now()
    WHERE id = :id
    """
)

_TOUCH_RECORD_SQL = text(
    """
    UPDATE records SET source_file = :source_file, retrieved_at = :retrieved_at,
        last_ingestion_run_id = :run_id
    WHERE id = :id
    """
)

_DELETE_CHILDREN_SQL = (
    text("DELETE FROM record_vehicles WHERE record_id IN :ids").bindparams(bindparam("ids", expanding=True)),
    text("DELETE FROM record_components WHERE record_id IN :ids").bindparams(
        bindparam("ids", expanding=True)
    ),
)

_DELETE_CHUNKS_SQL = text("DELETE FROM chunks WHERE record_id IN :ids").bindparams(
    bindparam("ids", expanding=True)
)

_INSERT_VEHICLE_SQL = text(
    """
    INSERT INTO record_vehicles (record_id, make, make_display, model, model_display, model_year)
    VALUES (:record_id, :make, :make_display, :model, :model_display, :model_year)
    """
)

_INSERT_COMPONENT_SQL = text(
    """
    INSERT INTO record_components (record_id, component, component_raw)
    VALUES (:record_id, :component, :component_raw)
    """
)

_INSERT_CHUNK_SQL = text(
    """
    INSERT INTO chunks (id, record_id, chunking_strategy, chunk_index, text, start_offset, end_offset,
                        token_count)
    VALUES (:id, :record_id, :chunking_strategy, :chunk_index, :text, :start_offset, :end_offset,
            :token_count)
    """
)


@dataclass(slots=True)
class UpsertCounts:
    """Outcome of an upsert. ``inserted + updated + unchanged`` is the number of records handled."""

    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    chunks_written: int = 0

    @property
    def records(self) -> int:
        return self.inserted + self.updated + self.unchanged

    def add(self, other: UpsertCounts) -> None:
        self.inserted += other.inserted
        self.updated += other.updated
        self.unchanged += other.unchanged
        self.chunks_written += other.chunks_written


def _record_params(record: Record) -> dict[str, Any]:
    params: dict[str, Any] = {
        "id": record.id,
        "type": record.type.value,
        "source_id": record.source_id,
        "title": record.title,
        "vehicle_summary": record.vehicle_summary,
        "body_text": record.body_text,
        "content_hash": record.content_hash,
        "source_file": record.source_file,
        "retrieved_at": record.retrieved_at,
        "run_id": record.last_ingestion_run_id,
        "report_date": None,
        "manufacturer": None,
        "defect_summary": None,
        "consequence": None,
        "remedy": None,
        "potentially_affected": None,
        "incident_date": None,
        "complaint_date": None,
        "narrative": None,
        "crash": None,
        "fire": None,
        "injuries": None,
        "deaths": None,
    }
    if isinstance(record, Recall):
        params.update(
            report_date=record.report_date,
            manufacturer=record.manufacturer,
            defect_summary=record.defect_summary,
            consequence=record.consequence,
            remedy=record.remedy,
            potentially_affected=record.potentially_affected,
        )
    elif isinstance(record, Complaint):
        params.update(
            incident_date=record.incident_date,
            complaint_date=record.complaint_date,
            narrative=record.narrative,
            crash=record.crash,
            fire=record.fire,
            injuries=record.injuries,
            deaths=record.deaths,
        )
    return params


def _child_rows(
    records: Sequence[Record],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    vehicles = [
        {
            "record_id": r.id,
            "make": v.make,
            "make_display": v.make_display,
            "model": v.model,
            "model_display": v.model_display,
            "model_year": v.model_year,
        }
        for r in records
        for v in r.vehicles
    ]
    components = [
        {"record_id": r.id, "component": c.component, "component_raw": c.component_raw}
        for r in records
        for c in r.components
    ]
    return vehicles, components


def _chunk_row(chunk: Chunk) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "record_id": chunk.record_id,
        "chunking_strategy": chunk.chunking_strategy,
        "chunk_index": chunk.chunk_index,
        "text": chunk.text,
        "start_offset": chunk.start_offset,
        "end_offset": chunk.end_offset,
        "token_count": chunk.token_count,
    }


class RecordStore:
    """Upserts records into ``records`` and the tables that hang off them."""

    def __init__(
        self,
        target: Engine | Connection,
        *,
        strategy: ChunkingStrategy = DEFAULT_V1,
        counter: TokenCounter = count_tokens,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._target = target
        self.strategy = strategy
        self.counter = counter
        self.batch_size = batch_size

    @contextmanager
    def _connection(self) -> Iterator[Connection]:
        if isinstance(self._target, Engine):
            with self._target.begin() as connection:
                yield connection
        else:
            yield self._target

    def upsert(self, records: Iterable[Record]) -> UpsertCounts:
        """Upsert every record; the counts add up over all batches."""
        total = UpsertCounts()
        batch: list[Record] = []
        for record in records:
            batch.append(record)
            if len(batch) >= self.batch_size:
                total.add(self._upsert_batch(batch))
                batch = []
        if batch:
            total.add(self._upsert_batch(batch))
        return total

    def _upsert_batch(self, records: list[Record]) -> UpsertCounts:
        # Later duplicates of one ID in a batch win (a file can repeat a record).
        unique = {record.id: record for record in records}
        batch = list(unique.values())
        with self._connection() as connection:
            return self._upsert_in(connection, batch)

    def _upsert_in(self, connection: Connection, batch: list[Record]) -> UpsertCounts:
        ids = [record.id for record in batch]
        existing = {
            str(row[0]): str(row[1]).strip() for row in connection.execute(_EXISTING_SQL, {"ids": ids})
        }
        has_chunks = {
            str(row[0])
            for row in connection.execute(_WITH_CHUNKS_SQL, {"ids": ids, "strategy": self.strategy.name})
        }
        new = [r for r in batch if r.id not in existing]
        changed = [r for r in batch if r.id in existing and existing[r.id] != r.content_hash]
        same = [r for r in batch if r.id in existing and existing[r.id] == r.content_hash]
        counts = UpsertCounts(inserted=len(new), updated=len(changed), unchanged=len(same))

        if new:
            connection.execute(_INSERT_RECORD_SQL, [_record_params(r) for r in new])
        if changed:
            connection.execute(_UPDATE_RECORD_SQL, [_record_params(r) for r in changed])
            connection.execute(_DELETE_CHUNKS_SQL, {"ids": [r.id for r in changed]})
        if same:
            connection.execute(_TOUCH_RECORD_SQL, [_record_params(r) for r in same])

        # Children are always rewritten: display values and component mapping may have changed.
        rewrite = changed + same
        if rewrite:
            for statement in _DELETE_CHILDREN_SQL:
                connection.execute(statement, {"ids": [r.id for r in rewrite]})
        vehicles, components = _child_rows(new + rewrite)
        if vehicles:
            connection.execute(_INSERT_VEHICLE_SQL, vehicles)
        if components:
            connection.execute(_INSERT_COMPONENT_SQL, components)

        need_chunks = new + changed + [r for r in same if r.id not in has_chunks]
        rows = [
            _chunk_row(chunk)
            for record in need_chunks
            for chunk in chunk_record(record, self.strategy, self.counter)
        ]
        if rows:
            connection.execute(_INSERT_CHUNK_SQL, rows)
        counts.chunks_written = len(rows)
        return counts


def record_run_totals(
    target: Engine | Connection,
    run_id: UUID,
    *,
    upsert: UpsertCounts,
    records_out_of_scope: int,
    unmapped_components: Counter[str],
    pii_replacements: int,
    extra_counts: dict[str, int] | None = None,
) -> None:
    """Write the totals of the record stage into ``ingestion_runs`` (the report reads them, DATA-10).

    ``counts`` is merged key by key into the run's jsonb, so other stages keep their numbers.
    ``unmapped_components`` is flattened into the ``text[]`` column: raw strings, most frequent first, ties
    by name; the per-string record counts are in ``counts.unmapped_component_records``.
    """
    counts: dict[str, int] = {
        "records_inserted": upsert.inserted,
        "records_updated": upsert.updated,
        "records_unchanged": upsert.unchanged,
        "chunks_written": upsert.chunks_written,
        "records_out_of_scope": records_out_of_scope,
        "unmapped_component_records": sum(unmapped_components.values()),
        **(extra_counts or {}),
    }
    ordered = [raw for raw, _ in sorted(unmapped_components.items(), key=lambda item: (-item[1], item[0]))]
    statement = text(
        """
        UPDATE ingestion_runs
        SET counts = counts || CAST(:counts AS jsonb),
            unmapped_components = CAST(:unmapped AS text[]),
            pii_replacements = :pii
        WHERE id = :run_id
        """
    )
    params = {"counts": json.dumps(counts), "unmapped": ordered, "pii": pii_replacements, "run_id": run_id}
    if isinstance(target, Engine):
        with target.begin() as connection:
            connection.execute(statement, params)
    else:
        target.execute(statement, params)
