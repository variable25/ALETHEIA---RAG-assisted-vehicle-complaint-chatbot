"""End-to-end idempotency over the fixture files (FR-ING-05): parse, build records, upsert, repeat.

The record-level cases live in ``test_recordstore.py``; these tests run the whole record stage the way a
real load does and compare the database state before and after a rerun and after an edited file.
"""

from __future__ import annotations

import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from aletheia_data.ingestion.build_records import Provenance, RecordBuilder
from aletheia_data.ingestion.normalise import Normaliser
from aletheia_data.ingestion.parse_complaints import parse_complaints
from aletheia_data.ingestion.parse_recalls import parse_recalls
from aletheia_data.ingestion.recordstore import RecordStore, UpsertCounts
from aletheia_data.ingestion.scope import DEFAULT_SCOPE, ScopeFilter
from sqlalchemy import Connection, text

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
RETRIEVED = datetime(2026, 12, 2, 9, 30, tzinfo=UTC)
NEW_RUN = (
    "INSERT INTO ingestion_runs (scope, status, finished_at) VALUES ('{}', 'success', now()) RETURNING id"
)
OLD_REMEDY = "Dealers will update the software, free of charge."
NEW_REMEDY = "Dealers will replace the controller, free of charge."
OLD_NARRATIVE = "The engine stalled at 40 mph"
NEW_NARRATIVE = "The engine cut out at 40 mph"


def _load(
    conn: Connection, run_id: uuid.UUID, complaints: Path, recalls: Path, **store_kwargs: int
) -> UpsertCounts:
    """The record stage: parse both files, build records, upsert them."""
    normaliser = Normaliser.from_reference()
    scope = ScopeFilter(DEFAULT_SCOPE, aliases=normaliser.aliases)
    builder = RecordBuilder(normaliser, scope)
    provenance = Provenance(source_file="FIXTURE.zip", retrieved_at=RETRIEVED, run_id=run_id)
    records = [
        *builder.complaints(parse_complaints(complaints, row_filter=scope.row_filter), provenance),
        *builder.recalls(parse_recalls(recalls, row_filter=scope.row_filter), provenance),
    ]
    assert records
    return RecordStore(conn, **store_kwargs).upsert(records)


def _snapshot(conn: Connection) -> dict[str, list[tuple[object, ...]]]:
    """All content of the load (run IDs and timestamps excluded: they differ between runs by design)."""
    queries = {
        "records": "SELECT id, type::text, source_id, title, vehicle_summary, body_text, content_hash, "
        "report_date, manufacturer, defect_summary, consequence, remedy, potentially_affected, "
        "incident_date, complaint_date, narrative, crash, fire, injuries, deaths, source_file "
        "FROM records ORDER BY id",
        "vehicles": "SELECT * FROM record_vehicles ORDER BY record_id, make, model, model_year",
        "components": "SELECT * FROM record_components ORDER BY record_id, component_raw",
        "chunks": "SELECT * FROM chunks ORDER BY record_id, chunking_strategy, chunk_index",
    }
    return {name: [tuple(row) for row in conn.execute(text(sql))] for name, sql in queries.items()}


def _edited_copy(source: Path, target: Path, old: str, new: str) -> Path:
    content = source.read_bytes()
    assert old.encode() in content
    target.write_bytes(content.replace(old.encode(), new.encode()))
    return target


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    complaints = shutil.copy(FIXTURES / "complaints_sample.txt", tmp_path / "complaints.txt")
    recalls = shutil.copy(FIXTURES / "recalls_sample.txt", tmp_path / "recalls.txt")
    return Path(complaints), Path(recalls)


def test_FR_ING_05_the_same_files_twice_give_the_same_database_state(
    conn: Connection, run_id: uuid.UUID, files: tuple[Path, Path]
) -> None:
    first = _load(conn, run_id, *files)
    assert first.inserted > 0
    assert first.updated == first.unchanged == 0
    before = _snapshot(conn)
    chunk_total = len(before["chunks"])
    assert chunk_total >= first.inserted  # at least one chunk per record

    second = _load(conn, conn.execute(text(NEW_RUN)).scalar_one(), *files)
    assert (second.inserted, second.updated, second.chunks_written) == (0, 0, 0)
    assert second.unchanged == first.inserted
    assert _snapshot(conn) == before


def test_FR_ING_05_a_third_run_with_small_batches_is_still_a_no_op(
    conn: Connection, run_id: uuid.UUID, files: tuple[Path, Path]
) -> None:
    _load(conn, run_id, *files)
    before = _snapshot(conn)
    again = _load(conn, conn.execute(text(NEW_RUN)).scalar_one(), *files, batch_size=2)
    assert (again.inserted, again.updated) == (0, 0)
    assert _snapshot(conn) == before


def test_FR_ING_05_changed_remedy_updates_only_that_recall_and_replaces_its_chunk(
    conn: Connection, run_id: uuid.UUID, files: tuple[Path, Path], tmp_path: Path
) -> None:
    complaints, recalls = files
    first = _load(conn, run_id, complaints, recalls)
    before = _snapshot(conn)
    old_ids = {
        row[0] for row in conn.execute(text("SELECT id FROM chunks WHERE record_id = 'recall:23V456000'"))
    }
    assert old_ids

    edited_file = _edited_copy(recalls, tmp_path / "recalls_new.txt", OLD_REMEDY, NEW_REMEDY)
    second = _load(conn, conn.execute(text(NEW_RUN)).scalar_one(), complaints, edited_file)
    edited = conn.execute(
        text("SELECT count(*) FROM records WHERE type = 'recall' AND remedy = :remedy"),
        {"remedy": NEW_REMEDY},
    ).scalar_one()
    assert edited >= 1  # only the in-scope campaigns of the file are records
    assert second.inserted == 0
    assert second.updated == edited
    assert second.unchanged == first.inserted - edited

    new_rows = conn.execute(text("SELECT id, text FROM chunks WHERE record_id = 'recall:23V456000'")).all()
    assert len(new_rows) == 1
    assert new_rows[0][0] not in old_ids
    assert "replace the controller" in new_rows[0][1]
    assert "update the software" not in new_rows[0][1]

    touched = {
        row[0]
        for row in conn.execute(
            text("SELECT id FROM records WHERE type = 'recall' AND remedy = :remedy"), {"remedy": NEW_REMEDY}
        )
    }
    after = _snapshot(conn)
    assert [r for r in after["chunks"] if r[1] not in touched] == [
        r for r in before["chunks"] if r[1] not in touched
    ]


def test_FR_ING_05_changed_complaint_narrative_is_rechunked(
    conn: Connection, run_id: uuid.UUID, files: tuple[Path, Path], tmp_path: Path
) -> None:
    complaints, recalls = files
    _load(conn, run_id, complaints, recalls)
    old = {
        row[0] for row in conn.execute(text("SELECT id FROM chunks WHERE record_id = 'complaint:11000001'"))
    }
    edited = _edited_copy(complaints, tmp_path / "complaints_new.txt", OLD_NARRATIVE, NEW_NARRATIVE)
    second = _load(conn, conn.execute(text(NEW_RUN)).scalar_one(), edited, recalls)
    assert second.updated == 1
    new = conn.execute(text("SELECT id, text FROM chunks WHERE record_id = 'complaint:11000001'")).all()
    assert {row[0] for row in new}.isdisjoint(old)
    assert all("cut out" in row[1] for row in new)


def test_FR_ING_05_a_record_missing_from_a_newer_file_is_left_alone(
    conn: Connection, run_id: uuid.UUID, files: tuple[Path, Path], tmp_path: Path
) -> None:
    """The upsert never deletes: a newer file that lacks a record does not remove it."""
    complaints, recalls = files
    _load(conn, run_id, complaints, recalls)
    before = _snapshot(conn)
    lines = recalls.read_bytes().splitlines(keepends=True)
    dropped = lines[-1].split(b"	")[1]  # leave out the last campaign completely
    shorter = tmp_path / "recalls_short.txt"
    shorter.write_bytes(b"".join(line for line in lines if line.split(b"	")[1] != dropped))
    assert shorter.read_bytes() != recalls.read_bytes()
    second = _load(conn, conn.execute(text(NEW_RUN)).scalar_one(), complaints, shorter)
    assert (second.inserted, second.updated) == (0, 0)
    assert _snapshot(conn) == before
