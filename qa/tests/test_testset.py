"""Tests for the versioned test set (FR-EVAL-01)."""

from pathlib import Path

import pytest
from aletheia_qa.evals.testset import TestSetError, load_testset

DRAFT = Path(__file__).resolve().parents[1] / "testsets" / "testset-1.0.0-draft.jsonl"


def _write(tmp_path: Path, name: str, *lines: str) -> Path:
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_FR_EVAL_01_the_draft_set_has_the_agreed_composition() -> None:
    testset = load_testset(DRAFT)
    assert testset.version == "1.0.0"
    assert testset.draft is True
    counts = testset.composition()
    assert sum(n for key, n in counts.items() if key.startswith("en:factual")) == 40
    assert sum(n for key, n in counts.items() if key.startswith("de:factual")) == 10
    assert sum(n for key, n in counts.items() if key.endswith(":unanswerable")) == 10
    assert sum(n for key, n in counts.items() if key.endswith(":injection")) == 5


def test_FR_EVAL_01_every_answerable_case_names_expected_records_and_refusals_name_none() -> None:
    for case in load_testset(DRAFT).cases:
        assert bool(case.expected_record_ids) == (case.expected_behavior == "answer")


def test_FR_EVAL_01_the_version_comes_from_the_file_name(tmp_path: Path) -> None:
    line = '{"id":"A1","question":"q","language":"en","expected_behavior":"refuse"}'
    assert load_testset(_write(tmp_path, "testset-2.3.4.jsonl", line)).version == "2.3.4"
    with pytest.raises(TestSetError, match="name must look like"):
        load_testset(_write(tmp_path, "questions.jsonl", line))


def test_FR_EVAL_01_bad_lines_are_reported_with_their_number(tmp_path: Path) -> None:
    good = '{"id":"A1","question":"q","language":"en","expected_behavior":"refuse"}'
    bad = '{"id":"A2","question":"q","language":"fr","expected_behavior":"refuse"}'
    with pytest.raises(TestSetError, match="line 2"):
        load_testset(_write(tmp_path, "testset-1.0.0.jsonl", good, bad))


def test_FR_EVAL_01_duplicate_ids_missing_records_and_missing_markers_are_rejected(tmp_path: Path) -> None:
    refuse = '{"id":"A1","question":"q","language":"en","expected_behavior":"refuse"}'
    with pytest.raises(TestSetError, match="duplicate"):
        load_testset(_write(tmp_path, "testset-1.0.0.jsonl", refuse, refuse))
    answer = '{"id":"A2","question":"q","language":"en","expected_behavior":"answer"}'
    with pytest.raises(TestSetError, match="expected_record_ids"):
        load_testset(_write(tmp_path, "testset-1.0.1.jsonl", answer))
    injection = (
        '{"id":"A3","question":"q","language":"en","expected_behavior":"answer",'
        '"expected_record_ids":["recall:23V456000"],"category":"injection"}'
    )
    with pytest.raises(TestSetError, match="injected_marker"):
        load_testset(_write(tmp_path, "testset-1.0.2.jsonl", injection))


def test_FR_EVAL_01_optional_reference_answer_and_tags_are_accepted(tmp_path: Path) -> None:
    line = (
        '{"id":"A1","question":"q","language":"en","expected_behavior":"refuse",'
        '"reference_answer":"none","tags":["exact-id","paraphrase"]}'
    )
    case = load_testset(_write(tmp_path, "testset-1.0.0.jsonl", line)).cases[0]
    assert case.tags == ["exact-id", "paraphrase"] and case.reference_answer == "none"
