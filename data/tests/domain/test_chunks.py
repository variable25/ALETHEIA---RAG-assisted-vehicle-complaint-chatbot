import json
from typing import Any
from uuid import UUID

import pytest
from aletheia_data.domain import Chunk, Citation
from pydantic import ValidationError

CHUNK_ID = UUID("00000000-0000-4000-8000-0000000000c1")


def _chunk(**overrides: Any) -> Chunk:
    data: dict[str, Any] = {
        "id": CHUNK_ID,
        "record_id": "complaint:11633472",
        "chunking_strategy": "default-v1",
        "chunk_index": 0,
        "text": "The brakes failed.",
        "start_offset": 0,
        "end_offset": 18,
        "token_count": 4,
    }
    data.update(overrides)
    return Chunk(**data)


def test_FR_ING_06_chunk_valid() -> None:
    chunk = _chunk()
    assert (chunk.start_offset, chunk.end_offset) == (0, 18)


def test_FR_ING_06_chunk_offsets_end_after_start() -> None:
    with pytest.raises(ValidationError, match="end_offset"):
        _chunk(start_offset=5, end_offset=5)
    with pytest.raises(ValidationError, match="end_offset"):
        _chunk(start_offset=10, end_offset=3)


def test_FR_ING_06_chunk_offsets_non_negative() -> None:
    with pytest.raises(ValidationError):
        _chunk(start_offset=-1, end_offset=5)
    assert _chunk(start_offset=0, end_offset=1).end_offset == 1


def test_FR_ING_06_chunk_index_and_token_count_non_negative() -> None:
    with pytest.raises(ValidationError):
        _chunk(chunk_index=-1)
    with pytest.raises(ValidationError):
        _chunk(token_count=-1)
    assert _chunk(chunk_index=3, token_count=0).chunk_index == 3


def test_FR_ING_06_chunk_requires_text_and_strategy() -> None:
    with pytest.raises(ValidationError):
        _chunk(text="  ")
    with pytest.raises(ValidationError):
        _chunk(chunking_strategy="")


def test_FR_ING_06_chunk_record_id_must_be_valid() -> None:
    for bad in ("11633472", "complaint:abc", "recall:23v456000", "thing:1"):
        with pytest.raises(ValidationError, match="record_id"):
            _chunk(record_id=bad)
    assert _chunk(record_id="recall:23V456000").record_id == "recall:23V456000"


def test_FR_UI_05_excerpt_two_lines() -> None:
    chunk = _chunk(text="Line one.\n\n  Line two.  \nLine three.")
    assert chunk.excerpt() == "Line one. Line two. …"
    assert chunk.excerpt(lines=3) == "Line one. Line two. Line three."
    assert chunk.excerpt(lines=1) == "Line one. …"


def test_FR_UI_05_excerpt_single_line_uses_sentences() -> None:
    chunk = _chunk(text="The brakes failed. I hit the car ahead! Nobody was hurt? Luckily.")
    assert chunk.excerpt() == "The brakes failed. I hit the car ahead! …"
    assert chunk.excerpt(lines=4).endswith("Luckily.")
    assert "…" not in chunk.excerpt(lines=4)


def test_FR_UI_05_excerpt_short_text_unchanged() -> None:
    assert _chunk(text="Short text.").excerpt() == "Short text."
    assert _chunk(text="Short text.").excerpt(lines=1) == "Short text."


def test_FR_UI_05_excerpt_truncates_long_text_at_word_boundary() -> None:
    chunk = _chunk(text="word " * 100)
    result = chunk.excerpt(max_chars=40)
    assert len(result) <= 40
    assert result.endswith(" …")
    assert result == "word word word word word word word …"


def test_FR_UI_05_excerpt_truncates_unbroken_text() -> None:
    result = _chunk(text="x" * 500).excerpt(max_chars=20)
    assert len(result) == 20
    assert result.endswith(" …")


def test_FR_UI_05_excerpt_collapses_whitespace() -> None:
    assert _chunk(text="a   b\t c").excerpt() == "a b c"


def test_FR_UI_05_excerpt_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        _chunk().excerpt(lines=0)
    with pytest.raises(ValueError):
        _chunk().excerpt(max_chars=2)


def _citation(**overrides: Any) -> Citation:
    data: dict[str, Any] = {
        "n": 1,
        "record_id": "recall:23V456000",
        "chunk_id": CHUNK_ID,
        "offsets": (0, 20),
    }
    data.update(overrides)
    return Citation(**data)


def test_FR_GEN_03_citation_valid() -> None:
    citation = _citation()
    assert citation.offsets == (0, 20)
    assert citation.chunk_id == CHUNK_ID


def test_FR_GEN_03_citation_n_at_least_one() -> None:
    with pytest.raises(ValidationError):
        _citation(n=0)
    assert _citation(n=6).n == 6


def test_FR_GEN_03_citation_offsets_start_before_end() -> None:
    for bad in [(5, 5), (9, 3), (-1, 4)]:
        with pytest.raises(ValidationError, match="offsets"):
            _citation(offsets=bad)
    with pytest.raises(ValidationError):
        _citation(offsets=(1, 2, 3))


def test_FR_GEN_03_citation_record_id_must_be_valid() -> None:
    with pytest.raises(ValidationError, match="record_id"):
        _citation(record_id="not-an-id")


def test_FR_GEN_03_citation_serialises_offsets_as_list() -> None:
    citation = _citation(offsets=(3, 9))
    assert citation.model_dump()["offsets"] == [3, 9]
    assert citation.model_dump(mode="json") == {
        "n": 1,
        "record_id": "recall:23V456000",
        "chunk_id": str(CHUNK_ID),
        "offsets": [3, 9],
    }


def test_FR_GEN_03_citation_json_round_trip() -> None:
    citation = _citation(n=2, offsets=(10, 40))
    text = citation.model_dump_json()
    assert json.loads(text)["offsets"] == [10, 40]
    assert Citation.model_validate_json(text) == citation
    assert Citation.model_validate(json.loads(text)).offsets == (10, 40)


def test_FR_GEN_03_citation_list_round_trip_matches_stored_jsonb_shape() -> None:
    stored = [{"n": 1, "record_id": "complaint:11633472", "chunk_id": str(CHUNK_ID), "offsets": [0, 5]}]
    parsed = [Citation.model_validate(item) for item in stored]
    assert [c.model_dump(mode="json") for c in parsed] == stored
