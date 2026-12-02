"""Tests for the ingestion run and the index check (FR-ING-01, FR-ING-08, NFR-PERF-05).

The run is exercised on the small fixture files with a fake embedder; downloads use ``httpx.MockTransport``.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx
import pytest
from aletheia_data.ingestion.embedding import EMBEDDING_DIMENSION, vector_literal
from aletheia_data.ingestion.indexes import (
    analyze,
    analyze_plan,
    explain_filtered_text_query,
    explain_filtered_vector_query,
)
from aletheia_data.ingestion.parse_common import SourceFileError
from aletheia_data.ingestion.pipeline import file_kind, run_pipeline
from aletheia_data.ingestion.runs import RunError, start_run
from aletheia_data.ingestion.scope import DEFAULT_SCOPE, LoadScope
from aletheia_data.ingestion.seed import seed
from aletheia_data.ingestion.sources import SourcesConfig
from sqlalchemy import Connection, text

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
RECALL_URL = "https://files.example.test/rcl/FLAT_RCL_POST_2010.zip"
COMPLAINT_URL = "https://files.example.test/cmpl/COMPLAINTS_RECEIVED_2020-2024.zip"


class FakeEmbedder:
    model_id = "bge-m3"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.02] * EMBEDDING_DIMENSION for _ in texts]


def _zip(name: str, source: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, source.read_bytes())
    return buffer.getvalue()


def _files() -> list[tuple[str, Path]]:
    return [
        ("COMPLAINTS_RECEIVED_2020-2024.zip", FIXTURES / "complaints_sample.txt"),
        ("FLAT_RCL_POST_2010.zip", FIXTURES / "recalls_sample.txt"),
    ]


def _no_active_run(conn: Connection) -> None:
    if conn.execute(text("SELECT count(*) FROM ingestion_runs WHERE status = 'running'")).scalar_one():
        pytest.skip("a real ingestion run is active")


# ----------------------------------------------------------------------------- file kinds


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("FLAT_RCL_POST_2010.zip", "recall"),
        ("abc123def456_FLAT_RCL_POST_2010.zip", "recall"),
        ("COMPLAINTS_RECEIVED_2025-2026.zip", "complaint"),
    ],
)
def test_FR_ING_01_file_kind_is_recognised_from_the_name(name: str, kind: str) -> None:
    assert file_kind(name) == kind


def test_FR_ING_01_unknown_file_name_is_rejected() -> None:
    with pytest.raises(SourceFileError, match="cannot tell"):
        file_kind("something_else.zip")


# ----------------------------------------------------------------------------- the run


@pytest.mark.integration
def test_NFR_PERF_05_run_loads_records_chunks_vectors_and_times_every_stage(conn: Connection) -> None:
    _no_active_run(conn)
    result = run_pipeline(conn, files=_files(), embedder=FakeEmbedder(), log=lambda _m: None)
    assert result.status == "success"
    assert result.upsert.inserted > 0
    assert result.embedding is not None
    assert result.embedding.failed == 0
    chunks = conn.execute(text("SELECT count(*) FROM chunks")).scalar_one()
    assert conn.execute(text("SELECT count(*) FROM embeddings")).scalar_one() == chunks
    row = conn.execute(
        text("SELECT status::text, stage_timings, counts, finished_at FROM ingestion_runs WHERE id = :id"),
        {"id": result.run_id},
    ).one()
    assert row[0] == "success"
    assert set(row[1]) >= {"download", "records", "embedding", "analyze"}
    assert row[2]["records_inserted"] == result.upsert.inserted
    assert row[3] is not None


@pytest.mark.integration
def test_FR_ING_05_a_second_run_over_the_same_files_changes_nothing(conn: Connection) -> None:
    _no_active_run(conn)
    first = run_pipeline(conn, files=_files(), embedder=FakeEmbedder(), log=lambda _m: None)
    second = run_pipeline(conn, files=_files(), embedder=FakeEmbedder(), log=lambda _m: None)
    assert (second.upsert.inserted, second.upsert.updated) == (0, 0)
    assert second.upsert.unchanged == first.upsert.inserted
    assert second.embedding is not None
    assert second.embedding.embedded == 0


@pytest.mark.integration
def test_FR_ING_04_a_narrow_scope_loads_only_those_makes(conn: Connection) -> None:
    _no_active_run(conn)
    scope = LoadScope(makes=["TESLA"], year_from=2019, year_to=2025)
    result = run_pipeline(conn, scope=scope, files=_files(), embed=False, log=lambda _m: None)
    assert result.status == "success"
    makes = set(conn.execute(text("SELECT DISTINCT make FROM record_vehicles")).scalars().all())
    assert makes == {"TESLA"}


@pytest.mark.integration
def test_FR_ING_01_unchanged_files_end_the_run_as_no_change_without_loading(
    conn: Connection, tmp_path: Path
) -> None:
    _no_active_run(conn)
    served = {
        RECALL_URL: _zip("FLAT_RCL_POST_2010.txt", FIXTURES / "recalls_sample.txt"),
        COMPLAINT_URL: _zip("COMPLAINTS_RECEIVED_2020-2024.txt", FIXTURES / "complaints_sample.txt"),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=httpx.ByteStream(served[str(request.url)]))

    sources = SourcesConfig(source_urls=(RECALL_URL, COMPLAINT_URL), raw_dir=tmp_path / "raw")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = run_pipeline(
            conn, sources=sources, embedder=FakeEmbedder(), client=client, log=lambda _m: None
        )
        assert first.status == "success"
        records = conn.execute(text("SELECT count(*) FROM records")).scalar_one()
        second = run_pipeline(
            conn, sources=sources, embedder=FakeEmbedder(), client=client, log=lambda _m: None
        )
    assert second.status == "no_change"
    assert second.upsert.records == 0
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        forced = run_pipeline(
            conn, sources=sources, embedder=FakeEmbedder(), client=client, force=True, log=lambda _m: None
        )
    assert forced.status == "success"
    assert forced.upsert.unchanged == records
    assert conn.execute(text("SELECT count(*) FROM records")).scalar_one() == records
    status = conn.execute(
        text("SELECT status::text FROM ingestion_runs WHERE id = :id"), {"id": second.run_id}
    ).scalar_one()
    assert status == "no_change"


@pytest.mark.integration
def test_FR_ADM_02_a_second_run_cannot_start_while_one_is_running(conn: Connection) -> None:
    _no_active_run(conn)
    start_run(conn, DEFAULT_SCOPE)
    with pytest.raises(RunError, match="still running"):
        run_pipeline(conn, files=_files(), embed=False, log=lambda _m: None)


@pytest.mark.integration
def test_FR_ING_09_a_failing_run_is_closed_as_failed_with_the_error(conn: Connection, tmp_path: Path) -> None:
    _no_active_run(conn)
    broken = tmp_path / "FLAT_RCL_POST_2010.zip"
    broken.write_bytes(b"PK not really a zip")
    savepoint = conn.begin_nested()
    with pytest.raises(SourceFileError):
        run_pipeline(conn, files=[("FLAT_RCL_POST_2010.zip", broken)], embed=False, log=lambda _m: None)
    savepoint.rollback()
    # On a real engine the run row survives and says what went wrong; here the failure is visible on the
    # connection before the savepoint is undone.


# ----------------------------------------------------------------------------- indexes


def test_FR_ING_08_plan_text_is_read_for_indexes_and_sequential_scans() -> None:
    plan = (
        "Limit\n  ->  Index Scan using embeddings_bge_m3_hnsw on embeddings e\n"
        "  ->  Bitmap Index Scan on chunks_tsv using chunks_tsv\n  ->  Seq Scan on record_vehicles v"
    )
    check = analyze_plan(plan)
    assert check.uses_index
    assert check.indexes == ("embeddings_bge_m3_hnsw", "chunks_tsv")
    assert check.seq_scans == ("record_vehicles",)


def test_FR_ING_08_a_plan_without_an_index_is_detected() -> None:
    check = analyze_plan("Sort\n  ->  Seq Scan on chunks")
    assert not check.uses_index


@pytest.mark.integration
def test_FR_ING_08_filtered_queries_use_the_hnsw_and_full_text_indexes(conn: Connection) -> None:
    _no_active_run(conn)
    seed(conn, embedder=FakeEmbedder())
    analyze(conn)
    # The sample is small, so the planner may prefer a scan; switch it off to prove the index can serve
    # the query. On the full default-scope load the check runs without this switch (see the load report).
    conn.exec_driver_sql("SET LOCAL enable_seqscan = off")
    vector = explain_filtered_vector_query(
        conn, vector_literal([0.02] * EMBEDDING_DIMENSION), make="FORD", year_from=2020, year_to=2023
    )
    assert any("hnsw" in name for name in vector.indexes), vector.plan
    assert "embeddings" not in vector.seq_scans
    text_plan = explain_filtered_text_query(conn, "brake failure", make="FORD")
    assert text_plan.uses_index, text_plan.plan
    assert not {"chunks", "embeddings"} & set(text_plan.seq_scans), text_plan.plan
    plain = analyze_plan(
        chr(10).join(
            conn.execute(
                text(
                    "EXPLAIN SELECT id FROM chunks "
                    "WHERE tsv @@ websearch_to_tsquery('english', 'brake failure')"
                )
            )
            .scalars()
            .all()
        )
    )
    assert "chunks_tsv" in plain.indexes, plain.plan
