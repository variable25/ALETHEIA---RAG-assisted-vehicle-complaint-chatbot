"""Database tests for the idempotent record upsert (FR-ING-05, FR-ING-06)."""

from __future__ import annotations

import uuid
from collections import Counter
from datetime import UTC, date, datetime

import pytest
from aletheia_data.domain import Complaint, Recall, make_content_hash
from aletheia_data.domain.ids import complaint_id, recall_id
from aletheia_data.domain.vehicles import ComponentRef, Vehicle
from aletheia_data.ingestion.chunking import ChunkingStrategy
from aletheia_data.ingestion.recordstore import RecordStore, UpsertCounts, record_run_totals
from sqlalchemy import Connection, text

pytestmark = pytest.mark.integration

RETRIEVED = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)
VEHICLE = Vehicle(make="FORD", make_display="Ford", model="F-150", model_display="F-150", model_year=2021)
COMPONENT = ComponentRef(component="Brakes", component_raw="SERVICE BRAKES")
VECTOR = "[" + ",".join(["0.1"] * 1024) + "]"
NEW_RUN = (
    "INSERT INTO ingestion_runs (scope, status, finished_at) VALUES ('{}', 'success', now()) RETURNING id"
)


def _recall(run_id: uuid.UUID, remedy: str = "Dealers will replace the pump.") -> Recall:
    body = f"Recall 23V456000\nDefect: pump leaks.\nRemedy: {remedy}"
    return Recall(
        id=recall_id("23V456000"),
        source_id="23V456000",
        title="Recall 23V456000",
        vehicle_summary="Ford F-150 2021",
        vehicles=[VEHICLE],
        components=[COMPONENT],
        body_text=body,
        content_hash=make_content_hash(body, "recall-v1.d1"),
        source_file="R.zip",
        retrieved_at=RETRIEVED,
        last_ingestion_run_id=run_id,
        report_date=date(2023, 6, 1),
        defect_summary="Pump leaks.",
        remedy=remedy,
        manufacturer="Ford Motor Company",
        potentially_affected=1000,
    )


def _complaint(run_id: uuid.UUID, odi: str = "11000001", sentences: int = 3) -> Complaint:
    narrative = " ".join(f"Sentence {i} " + "word " * 40 + "end." for i in range(sentences))
    body = f"Brakes complaint\nNarrative: {narrative}"
    return Complaint(
        id=complaint_id(odi),
        source_id=odi,
        title="Brakes complaint",
        vehicle_summary="Ford F-150 2021",
        vehicles=[VEHICLE],
        components=[COMPONENT],
        body_text=body,
        content_hash=make_content_hash(body, "complaint-v1.d1"),
        source_file="C.zip",
        retrieved_at=RETRIEVED,
        last_ingestion_run_id=run_id,
        complaint_date=date(2021, 4, 5),
        narrative=narrative,
        crash=True,
        injuries=1,
    )


def _state(conn: Connection) -> dict[str, list[tuple[object, ...]]]:
    """Everything that must not change when the same load runs twice (run IDs and timestamps excluded)."""
    queries = {
        "records": "SELECT id, type::text, title, body_text, content_hash, report_date, manufacturer, "
        "defect_summary, remedy, potentially_affected, complaint_date, narrative, crash, injuries "
        "FROM records ORDER BY id",
        "vehicles": "SELECT * FROM record_vehicles ORDER BY record_id, make, model, model_year",
        "components": "SELECT * FROM record_components ORDER BY record_id, component_raw",
        "chunks": "SELECT id, record_id, chunking_strategy, chunk_index, text, start_offset, end_offset, "
        "token_count FROM chunks ORDER BY record_id, chunking_strategy, chunk_index",
    }
    return {name: [tuple(row) for row in conn.execute(text(sql))] for name, sql in queries.items()}


def _add_embedding(conn: Connection) -> None:
    chunk = conn.execute(text("SELECT id FROM chunks")).scalar_one()
    conn.execute(
        text(
            "INSERT INTO embeddings (chunk_id, embedding_model, vector) "
            "VALUES (:c, 'bge-m3', CAST(:v AS halfvec))"
        ),
        {"c": chunk, "v": VECTOR},
    )


def test_FR_ING_05_new_records_are_inserted_with_children_and_chunks(
    conn: Connection, run_id: uuid.UUID
) -> None:
    counts = RecordStore(conn).upsert([_recall(run_id), _complaint(run_id)])
    assert (counts.inserted, counts.updated, counts.unchanged) == (2, 0, 0)
    assert counts.chunks_written == 2
    assert conn.execute(text("SELECT count(*) FROM record_vehicles")).scalar_one() == 2
    row = conn.execute(
        text("SELECT potentially_affected, remedy FROM records WHERE id = :id"),
        {"id": recall_id("23V456000")},
    ).one()
    assert tuple(row) == (1000, "Dealers will replace the pump.")


def test_FR_ING_05_same_load_twice_gives_the_same_state(conn: Connection, run_id: uuid.UUID) -> None:
    records = [_recall(run_id), _complaint(run_id), _complaint(run_id, odi="11000002")]
    RecordStore(conn).upsert(records)
    first = _state(conn)
    second_run = conn.execute(text(NEW_RUN)).scalar_one()
    counts = RecordStore(conn).upsert(
        [r.model_copy(update={"last_ingestion_run_id": second_run}) for r in records]
    )
    assert (counts.inserted, counts.updated, counts.unchanged, counts.chunks_written) == (0, 0, 3, 0)
    assert _state(conn) == first
    runs = {row[0] for row in conn.execute(text("SELECT last_ingestion_run_id FROM records"))}
    assert runs == {second_run}


def test_FR_ING_05_changed_remedy_replaces_chunks_and_removes_the_old_ids(
    conn: Connection, run_id: uuid.UUID
) -> None:
    RecordStore(conn).upsert([_recall(run_id)])
    old_ids = {row[0] for row in conn.execute(text("SELECT id FROM chunks"))}
    counts = RecordStore(conn).upsert([_recall(run_id, remedy="Dealers will replace the hose.")])
    assert (counts.inserted, counts.updated, counts.unchanged) == (0, 1, 0)
    new = conn.execute(text("SELECT id, text FROM chunks")).all()
    assert len(new) == 1
    assert new[0][0] not in old_ids
    assert "hose" in new[0][1]
    assert "pump." not in new[0][1].split("Remedy:")[1]


def test_FR_ING_05_changed_record_drops_its_embeddings_with_the_old_chunks(
    conn: Connection, run_id: uuid.UUID
) -> None:
    RecordStore(conn).upsert([_recall(run_id)])
    _add_embedding(conn)
    RecordStore(conn).upsert([_recall(run_id, remedy="Another remedy.")])
    assert conn.execute(text("SELECT count(*) FROM embeddings")).scalar_one() == 0


def test_FR_ING_05_unchanged_record_keeps_chunks_and_embeddings(conn: Connection, run_id: uuid.UUID) -> None:
    RecordStore(conn).upsert([_recall(run_id)])
    _add_embedding(conn)
    RecordStore(conn).upsert([_recall(run_id)])
    assert conn.execute(text("SELECT count(*) FROM embeddings")).scalar_one() == 1


def test_FR_ING_05_unchanged_record_still_rewrites_display_and_component_rows(
    conn: Connection, run_id: uuid.UUID
) -> None:
    RecordStore(conn).upsert([_recall(run_id)])
    new_vehicle = VEHICLE.model_copy(update={"model_display": "F-150 Pickup"})
    new_component = ComponentRef(component="Other", component_raw="SERVICE BRAKES")
    changed = _recall(run_id).model_copy(update={"vehicles": [new_vehicle], "components": [new_component]})
    counts = RecordStore(conn).upsert([changed])
    assert counts.unchanged == 1
    assert conn.execute(text("SELECT model_display FROM record_vehicles")).scalar_one() == "F-150 Pickup"
    assert conn.execute(text("SELECT component FROM record_components")).scalar_one() == "Other"


def test_FR_ING_05_unchanged_record_without_chunks_gets_them(conn: Connection, run_id: uuid.UUID) -> None:
    RecordStore(conn).upsert([_recall(run_id)])
    conn.execute(text("DELETE FROM chunks"))
    counts = RecordStore(conn).upsert([_recall(run_id)])
    assert (counts.unchanged, counts.chunks_written) == (1, 1)


def test_FR_ING_06_two_strategies_coexist(conn: Connection, run_id: uuid.UUID) -> None:
    complaint = _complaint(run_id, sentences=30)
    RecordStore(conn).upsert([complaint])
    small = ChunkingStrategy(name="small-v1", max_tokens=100, overlap_tokens=10)
    RecordStore(conn, strategy=small).upsert([complaint])
    per_strategy = {
        str(row[0]): int(row[1])
        for row in conn.execute(text("SELECT chunking_strategy, count(*) FROM chunks GROUP BY 1"))
    }
    assert set(per_strategy) == {"default-v1", "small-v1"}
    assert per_strategy["small-v1"] > per_strategy["default-v1"]


def test_FR_ING_06_stored_offsets_extract_the_chunk_text_from_the_record(
    conn: Connection, run_id: uuid.UUID
) -> None:
    RecordStore(conn).upsert([_complaint(run_id, sentences=40)])
    rows = conn.execute(
        text(
            "SELECT c.text, substr(r.body_text, c.start_offset + 1, c.end_offset - c.start_offset) "
            "FROM chunks c JOIN records r ON r.id = c.record_id"
        )
    ).all()
    assert len(rows) > 1
    assert all(chunk_text == extracted for chunk_text, extracted in rows)


def test_FR_ING_05_batches_and_repeated_ids_in_one_load(conn: Connection, run_id: uuid.UUID) -> None:
    records = [_complaint(run_id, odi=str(11000000 + i)) for i in range(7)]
    records.append(_complaint(run_id, odi="11000003"))  # the file repeats a record
    counts = RecordStore(conn, batch_size=3).upsert(records)
    assert counts.inserted == 7
    assert conn.execute(text("SELECT count(*) FROM records")).scalar_one() == 7


def test_FR_ING_09_run_totals_are_written_to_the_run_row(conn: Connection, run_id: uuid.UUID) -> None:
    record_run_totals(
        conn,
        run_id,
        upsert=UpsertCounts(inserted=2, updated=1, unchanged=4, chunks_written=5),
        records_out_of_scope=9,
        unmapped_components=Counter({"B STRING": 1, "A STRING": 3, "C STRING": 1}),
        pii_replacements=12,
    )
    row = conn.execute(
        text("SELECT counts, unmapped_components, pii_replacements FROM ingestion_runs WHERE id = :id"),
        {"id": run_id},
    ).one()
    assert row[0]["records_inserted"] == 2
    assert row[0]["records_out_of_scope"] == 9
    assert row[0]["unmapped_component_records"] == 5
    assert row[1] == ["A STRING", "B STRING", "C STRING"]
    assert row[2] == 12
