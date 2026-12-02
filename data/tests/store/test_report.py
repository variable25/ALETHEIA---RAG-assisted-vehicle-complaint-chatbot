"""Tests for the ingestion report, progress and cancel (FR-ING-09, FR-ADM-02)."""

from __future__ import annotations

from pathlib import Path

import pytest
from aletheia_data.ingestion.embedding import EMBEDDING_DIMENSION
from aletheia_data.ingestion.parse_common import SourceFileError
from aletheia_data.ingestion.pipeline import run_pipeline
from aletheia_data.ingestion.report import (
    CONTRACT_STAGES,
    build_counts,
    build_stages,
    format_report,
    list_reports,
    load_report,
)
from aletheia_data.ingestion.runs import (
    cancel_requested,
    finish_run,
    request_cancel,
    run_status,
    start_run,
    update_stage,
)
from aletheia_data.ingestion.scope import DEFAULT_SCOPE
from sqlalchemy import Connection, text

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
CONTRACT_NAMES = ["download", "parse", "normalise", "chunk", "embed", "index"]


class FakeEmbedder:
    model_id = "bge-m3"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.02] * EMBEDDING_DIMENSION for _ in texts]


def _files() -> list[tuple[str, Path]]:
    return [
        ("COMPLAINTS_RECEIVED_2020-2024.zip", FIXTURES / "complaints_sample.txt"),
        ("FLAT_RCL_POST_2010.zip", FIXTURES / "recalls_sample.txt"),
    ]


def _no_active_run(conn: Connection) -> None:
    if conn.execute(text("SELECT count(*) FROM ingestion_runs WHERE status = 'running'")).scalar_one():
        pytest.skip("a real ingestion run is active")


# ----------------------------------------------------------------------------- pure functions


def test_FR_ING_09_counts_add_up_read_equals_the_four_parts() -> None:
    counts = build_counts(
        {
            "records_inserted": 10,
            "records_updated": 2,
            "records_unchanged": 5,
            "records_rejected": 3,
            "records_out_of_scope": 99,
            "chunks_written": 12,
            "embeddings_written": 12,
        }
    )
    assert counts.read == 10 + 2 + 5 + 3
    assert (counts.out_of_scope, counts.chunks, counts.embeddings) == (99, 12, 12)


def test_FR_ADM_02_stages_follow_the_contract_names_and_order() -> None:
    assert [name for name, _ in CONTRACT_STAGES] == CONTRACT_NAMES
    stages, current = build_stages({}, "running")
    assert [s.name for s in stages] == CONTRACT_NAMES
    assert {s.state for s in stages} == {"waiting"}
    assert current is None


def test_FR_ADM_02_the_running_stage_is_the_current_one() -> None:
    timings = {
        "download": {"state": "done", "progress": 1.0, "seconds": 3.0},
        "records": {"state": "running", "progress": 0.4, "detail": "file 2 of 4"},
    }
    stages, current = build_stages(timings, "running")
    assert current == "parse"
    by_name = {s.name: s for s in stages}
    assert by_name["download"].state == "done"
    assert (by_name["parse"].state, by_name["parse"].progress) == ("running", 0.4)
    assert by_name["embed"].state == "waiting"


def test_FR_ADM_02_a_run_from_before_progress_was_recorded_still_shows_its_embedding_stage() -> None:
    timings = {"embedding": {"seconds": 12.5, "model": "bge-m3"}, "records": {"seconds": 3.0}}
    stages, current = build_stages(timings, "success")
    by_name = {s.name: s for s in stages}
    assert (by_name["embed"].state, by_name["embed"].seconds) == ("done", 12.5)
    assert by_name["parse"].state == "done"
    assert current is None


# ----------------------------------------------------------------------------- database


@pytest.mark.integration
def test_FR_ING_09_a_finished_run_has_a_complete_report_and_the_counts_add_up(conn: Connection) -> None:
    _no_active_run(conn)
    result = run_pipeline(conn, files=_files(), embedder=FakeEmbedder(), log=lambda _m: None)
    report = load_report(conn, result.run_id)
    assert report is not None
    assert report.status == "success"
    assert report.finished_at is not None
    assert report.duration_seconds is not None
    assert report.duration_seconds >= 0
    assert [s.name for s in report.stages] == CONTRACT_NAMES
    assert {s.state for s in report.stages} == {"done"}
    assert all(s.seconds >= 0 for s in report.stages)
    assert report.current_stage is None
    counts = report.counts
    assert counts.read == counts.inserted + counts.updated + counts.unchanged + counts.rejected
    assert counts.inserted == result.upsert.inserted > 0
    assert counts.chunks > 0
    assert counts.embeddings == counts.chunks
    assert report.balanced
    assert report.embedding_model == "bge-m3"
    assert report.tokens > 0
    assert report.cost_eur == 0
    assert not report.partial
    text_report = format_report(report)
    assert "success" in text_report
    assert "bge-m3" in text_report


@pytest.mark.integration
def test_FR_ING_09_rejected_records_are_counted_and_listed_in_the_report(
    conn: Connection, tmp_path: Path
) -> None:
    _no_active_run(conn)
    source = (FIXTURES / "complaints_sample.txt").read_bytes().splitlines(keepends=True)
    bad = source[0].replace(b"\t11000001\t", b"\tnot-a-number\t", 1)
    broken = tmp_path / "COMPLAINTS_RECEIVED_2020-2024.txt"
    broken.write_bytes(b"".join([bad, *source[1:]]))
    result = run_pipeline(
        conn, files=[("COMPLAINTS_RECEIVED_2020-2024.txt", broken)], embed=False, log=lambda _m: None
    )
    report = load_report(conn, result.run_id)
    assert report is not None
    assert report.counts.rejected >= 1
    assert (
        report.counts.read
        == report.counts.inserted + report.counts.updated + report.counts.unchanged + report.counts.rejected
    )
    stored = conn.execute(
        text("SELECT count(*) FROM rejected_rows WHERE run_id = :id"), {"id": result.run_id}
    ).scalar_one()
    assert stored >= 1
    assert {s.state for s in report.stages if s.name in ("embed",)} == {"waiting"}


@pytest.mark.integration
def test_FR_ADM_02_progress_of_a_running_run_is_readable_while_it_runs(conn: Connection) -> None:
    _no_active_run(conn)
    run_id = start_run(conn, DEFAULT_SCOPE)
    update_stage(conn, run_id, "download", state="done", progress=1.0, seconds=4.2, detail="4 files")
    update_stage(conn, run_id, "records", state="running", progress=0.25, detail="FLAT_RCL: reading")
    report = load_report(conn, run_id)
    assert report is not None
    assert report.status == "running"
    assert report.finished_at is None
    assert report.current_stage == "parse"
    assert report.duration_seconds is not None
    parse = next(s for s in report.stages if s.name == "parse")
    assert (parse.state, parse.progress, parse.detail) == ("running", 0.25, "FLAT_RCL: reading")
    update_stage(conn, run_id, "records", state="running", progress=0.5)
    again = load_report(conn, run_id)
    assert again is not None
    assert next(s for s in again.stages if s.name == "parse").detail == "FLAT_RCL: reading"  # merged


@pytest.mark.integration
def test_FR_ADM_02_a_cancel_request_stops_the_load_and_keeps_what_was_stored(conn: Connection) -> None:
    _no_active_run(conn)
    calls = {"n": 0}

    def cancel_after_a_few_records() -> bool:
        calls["n"] += 1
        return calls["n"] > 6

    result = run_pipeline(
        conn,
        files=_files(),
        embedder=FakeEmbedder(),
        cancel=cancel_after_a_few_records,
        log=lambda _m: None,
    )
    assert result.cancelled
    assert result.status in ("partial", "cancelled")  # partial when records were written, else cancelled
    assert (result.status == "partial") == (result.upsert.records > 0)
    report = load_report(conn, result.run_id)
    assert report is not None
    assert report.status == result.status
    assert report.finished_at is not None
    assert report.partial == (report.counts.read > 0)
    # Nothing half-written: every stored record has its chunk, and no later stage ran.
    records = conn.execute(text("SELECT count(*) FROM records")).scalar_one()
    assert records == result.upsert.records
    orphans = conn.execute(
        text(
            "SELECT count(*) FROM records r "
            "WHERE NOT EXISTS (SELECT 1 FROM chunks c WHERE c.record_id = r.id)"
        )
    ).scalar_one()
    assert orphans == 0
    assert result.embedding is None


@pytest.mark.integration
def test_FR_ADM_02_cancelling_the_run_row_stops_the_embedding_and_a_rerun_finishes_the_work(
    conn: Connection,
) -> None:
    _no_active_run(conn)
    cancelled_runs: list[object] = []

    class CancellingEmbedder(FakeEmbedder):
        def embed(self, texts: list[str]) -> list[list[float]]:
            if not cancelled_runs:
                active = conn.execute(
                    text("SELECT id FROM ingestion_runs WHERE status = 'running'")
                ).scalar_one()
                assert request_cancel(conn, active)
                cancelled_runs.append(active)
            return super().embed(texts)

    first = run_pipeline(conn, files=_files(), embedder=CancellingEmbedder(), log=lambda _m: None)
    assert first.status == "partial"  # records were stored before the cancel arrived (D-33)
    assert run_status(conn, first.run_id) == "partial"
    cancelled_report = load_report(conn, first.run_id)
    assert cancelled_report is not None
    assert cancelled_report.cancel_requested
    chunks = conn.execute(text("SELECT count(*) FROM chunks")).scalar_one()
    embedded_after_cancel = conn.execute(text("SELECT count(*) FROM embeddings")).scalar_one()
    assert chunks > 0
    assert embedded_after_cancel <= chunks
    # A later run continues: records are unchanged, the missing vectors are added.
    second = run_pipeline(conn, files=_files(), embedder=FakeEmbedder(), log=lambda _m: None)
    assert second.status == "success"
    assert second.upsert.inserted == 0
    assert conn.execute(text("SELECT count(*) FROM embeddings")).scalar_one() == chunks


@pytest.mark.integration
def test_FR_ADM_02_request_cancel_only_affects_a_running_run(conn: Connection) -> None:
    _no_active_run(conn)
    run_id = start_run(conn, DEFAULT_SCOPE)
    finish_run(conn, run_id, "success")
    assert request_cancel(conn, run_id) is False
    assert run_status(conn, run_id) == "success"


@pytest.mark.integration
def test_FR_ADM_02_a_cancel_before_any_record_is_written_ends_the_run_as_cancelled(conn: Connection) -> None:
    _no_active_run(conn)
    result = run_pipeline(conn, files=_files(), embed=False, cancel=lambda: True, log=lambda _m: None)
    assert result.status == "cancelled"
    assert result.upsert.records == 0
    assert conn.execute(text("SELECT count(*) FROM records")).scalar_one() == 0
    report = load_report(conn, result.run_id)
    assert report is not None
    assert report.finished_at is not None


@pytest.mark.integration
def test_FR_ADM_02_request_cancel_sets_the_column_once_and_keeps_the_run_running(conn: Connection) -> None:
    _no_active_run(conn)
    run_id = start_run(conn, DEFAULT_SCOPE)
    assert request_cancel(conn, run_id) is True
    assert request_cancel(conn, run_id) is False  # already requested
    assert run_status(conn, run_id) == "running"
    assert cancel_requested(conn, run_id) is True


@pytest.mark.integration
def test_FR_ING_09_a_failed_run_reports_the_error_and_the_failed_stage(
    conn: Connection, tmp_path: Path
) -> None:
    _no_active_run(conn)
    broken = tmp_path / "FLAT_RCL_POST_2010.zip"
    broken.write_bytes(b"PK this is not a zip")
    nested = conn.begin_nested()
    with pytest.raises(SourceFileError):
        run_pipeline(conn, files=[("FLAT_RCL_POST_2010.zip", broken)], embed=False, log=lambda _m: None)
    run_id = conn.execute(text("SELECT id FROM ingestion_runs ORDER BY started_at DESC LIMIT 1")).scalar_one()
    report = load_report(conn, run_id)
    nested.rollback()
    assert report is not None
    assert report.status == "failed"
    assert report.error is not None
    assert "SourceFileError" in report.error
    assert next(s for s in report.stages if s.name == "parse").state == "failed"
    assert report.finished_at is not None


@pytest.mark.integration
def test_FR_ING_09_unknown_run_has_no_report_and_runs_are_listed_newest_first(conn: Connection) -> None:
    _no_active_run(conn)
    import uuid

    assert load_report(conn, uuid.uuid4()) is None
    first = start_run(conn, DEFAULT_SCOPE)
    finish_run(conn, first, "success")
    conn.execute(
        text("UPDATE ingestion_runs SET started_at = started_at - interval '1 hour' WHERE id = :id"),
        {"id": first},
    )  # one transaction means one now(): make the first run older
    second = start_run(conn, DEFAULT_SCOPE)
    finish_run(conn, second, "no_change")
    reports = list_reports(conn, 5)
    ids = [r.id for r in reports]
    assert ids.index(second) < ids.index(first)
