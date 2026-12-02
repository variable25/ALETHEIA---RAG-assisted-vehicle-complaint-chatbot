"""Tests for chunk strategy ``default-v1`` (FR-ING-06)."""

from __future__ import annotations

import itertools
from datetime import UTC, date, datetime
from uuid import UUID

import pytest
from aletheia_data.domain import Complaint, Recall, make_content_hash
from aletheia_data.domain.ids import complaint_id, recall_id
from aletheia_data.domain.vehicles import ComponentRef, Vehicle
from aletheia_data.ingestion.chunking import (
    DEFAULT_V1,
    ChunkingStrategy,
    chunk_id,
    chunk_record,
    chunk_spans,
    count_tokens,
)

RUN = UUID("00000000-0000-4000-8000-000000000001")
VEHICLE = Vehicle(make="FORD", make_display="Ford", model="F-150", model_display="F-150", model_year=2021)
COMPONENT = ComponentRef(component="Brakes", component_raw="SERVICE BRAKES")


def _complaint(body: str, odi: str = "11000001") -> Complaint:
    return Complaint(
        id=complaint_id(odi),
        source_id=odi,
        title="Brakes",
        vehicle_summary="Ford F-150 2021",
        vehicles=[VEHICLE],
        components=[COMPONENT],
        body_text=body,
        content_hash=make_content_hash(body),
        source_file="F.zip",
        retrieved_at=datetime(2026, 12, 2, tzinfo=UTC),
        last_ingestion_run_id=RUN,
        complaint_date=date(2021, 4, 5),
        narrative=body,
    )


def _recall(body: str) -> Recall:
    return Recall(
        id=recall_id("23V456000"),
        source_id="23V456000",
        title="Brakes",
        vehicle_summary="Ford F-150 2021",
        vehicles=[VEHICLE],
        components=[COMPONENT],
        body_text=body,
        content_hash=make_content_hash(body),
        source_file="R.zip",
        retrieved_at=datetime(2026, 12, 2, tzinfo=UTC),
        last_ingestion_run_id=RUN,
        report_date=date(2023, 6, 1),
        defect_summary="Defect.",
    )


def _sentences(count: int, words: int = 10) -> str:
    return " ".join(f"Sentence {i} " + "word " * (words - 3) + "end." for i in range(count))


def test_FR_ING_06_recall_is_one_chunk_covering_the_body() -> None:
    body = "Recall title\nDefect text. Remedy text.\n" + _sentences(200)
    chunks = chunk_record(_recall(body))
    assert len(chunks) == 1
    assert chunks[0].text == body.rstrip()
    assert (chunks[0].start_offset, chunks[0].end_offset) == (0, len(body.rstrip()))
    assert chunks[0].chunking_strategy == "default-v1"


def test_FR_ING_06_short_complaint_is_one_chunk() -> None:
    body = "Title\nNarrative: The brakes failed. I stopped."
    chunks = chunk_record(_complaint(body))
    assert [c.text for c in chunks] == [body]
    assert chunks[0].token_count == count_tokens(body)


def test_FR_ING_06_long_narrative_yields_chunks_within_budget_overlapping_at_sentences() -> None:
    body = "Title\n" + _sentences(120)  # about 1,200 tokens
    chunks = chunk_record(_complaint(body))
    assert len(chunks) == 3
    assert all(c.token_count <= 500 for c in chunks)
    for left, right in itertools.pairwise(chunks):
        assert right.start_offset < left.end_offset  # they overlap
        shared = body[right.start_offset : left.end_offset]
        assert 0 < count_tokens(shared) <= 50
    for chunk in chunks:
        assert chunk.text.rstrip().endswith(("end.", "Title"))  # never cut mid-sentence
        assert chunk.text[0].isalpha()


def test_FR_ING_06_offsets_extract_exactly_the_chunk_text() -> None:
    body = "Title\n  Odd   spacing here.\n" + _sentences(90) + "\n\nLast line without period"
    for chunk in chunk_record(_complaint(body)):
        assert body[chunk.start_offset : chunk.end_offset] == chunk.text


def test_FR_ING_06_chunks_cover_the_whole_text() -> None:
    body = "Title\n" + _sentences(150)
    chunks = chunk_record(_complaint(body))
    assert chunks[0].start_offset == 0
    assert chunks[-1].end_offset == len(body.rstrip())
    for left, right in itertools.pairwise(chunks):
        assert right.start_offset <= left.end_offset  # no gap


def test_FR_ING_06_sentence_longer_than_the_limit_is_split_at_words() -> None:
    body = "Short one. " + "word " * 1100 + "end. Tail sentence."
    chunks = chunk_record(_complaint(body))
    assert all(c.token_count <= 500 for c in chunks)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert body[chunk.start_offset : chunk.end_offset] == chunk.text
        assert not chunk.text.startswith(" ")


def test_FR_ING_06_chunk_indexes_are_consecutive_and_ids_deterministic() -> None:
    body = "Title\n" + _sentences(120)
    first = chunk_record(_complaint(body))
    second = chunk_record(_complaint(body))
    assert [c.chunk_index for c in first] == [0, 1, 2]
    assert [c.id for c in first] == [c.id for c in second]
    assert len({c.id for c in first}) == 3


def test_FR_ING_05_changed_text_gives_new_chunk_ids() -> None:
    old = chunk_record(_recall("Title\nRemedy: replace the pump."))[0]
    new = chunk_record(_recall("Title\nRemedy: replace the hose."))[0]
    assert old.id != new.id
    assert chunk_id(old.record_id, "default-v1", 0, old.text) == old.id


def test_FR_ING_06_a_different_strategy_uses_its_own_name_and_ids() -> None:
    body = "Title\n" + _sentences(60)
    small = ChunkingStrategy(name="small-v1", max_tokens=100, overlap_tokens=10)
    chunks = chunk_record(_complaint(body), small)
    assert len(chunks) > 3
    assert {c.chunking_strategy for c in chunks} == {"small-v1"}
    assert {c.id for c in chunks}.isdisjoint({c.id for c in chunk_record(_complaint(body))})


def test_FR_ING_06_blank_text_has_no_spans() -> None:
    assert chunk_spans("  \n ") == []


def test_FR_ING_06_default_strategy_values() -> None:
    assert (DEFAULT_V1.name, DEFAULT_V1.max_tokens, DEFAULT_V1.overlap_tokens) == ("default-v1", 500, 50)


@pytest.mark.parametrize(
    ("name", "limit", "overlap"), [("", 500, 50), ("x", 0, 0), ("x", 10, 10), ("x", 10, -1)]
)
def test_FR_ING_06_invalid_strategy_is_rejected(name: str, limit: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="must"):
        ChunkingStrategy(name=name, max_tokens=limit, overlap_tokens=overlap)
