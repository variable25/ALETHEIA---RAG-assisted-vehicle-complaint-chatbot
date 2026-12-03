"""Tests for the judge helpers and calibration (FR-EVAL-04, FR-EVAL-05) with a fake judge."""

import pytest
from aletheia_qa.judge.judge import calibrate, citation_precision, cited_sentences, faithfulness


def _judge(reply: str):
    return lambda _prompt: reply


def test_FR_EVAL_04_citation_precision_counts_supported_pairs() -> None:
    answer = "The hose leaks [1]. The fix is free [2]."
    sources = {1: "hose leaks", 2: "fix"}
    replies = iter(['{"supported": true}', '{"supported": false}'])
    assert citation_precision(lambda _p: next(replies), answer, sources) == 0.5


def test_FR_EVAL_04_unclear_judge_replies_and_missing_sources_count_against_the_answer() -> None:
    assert citation_precision(_judge("I think so"), "Claim [1].", {1: "x"}) == 0.0
    assert citation_precision(_judge('{"supported": true}'), "Claim [3].", {1: "x"}) == 0.0
    assert citation_precision(_judge('{"supported": true}'), "No citation here.", {}) is None


def test_FR_EVAL_04_cited_sentences_keep_the_marker_numbers() -> None:
    assert cited_sentences("A [1][2]. B. C [3].") == [("A.", [1, 2]), ("C.", [3])]


def test_FR_EVAL_04_faithfulness_is_supported_claims_over_claims() -> None:
    assert faithfulness(_judge('{"claims": 4, "supported": 3}'), "answer", ["s"]) == 0.75
    assert faithfulness(_judge('{"claims": 0, "supported": 0}'), "answer", ["s"]) is None
    assert faithfulness(_judge("nonsense"), "answer", ["s"]) is None


def test_FR_EVAL_05_calibration_accepts_at_80_percent_agreement() -> None:
    labels = {f"a{i}": True for i in range(5)}
    good: dict[str, bool | None] = {**{k: True for k in list(labels)[:4]}, "a4": False}
    result = calibrate(labels, good)
    assert (result.agreement, result.accepted, result.disagreements) == (0.8, True, ["a4"])
    assert calibrate(labels, {**good, "a3": None}).accepted is False
    with pytest.raises(ValueError):
        calibrate({}, {})


def test_FR_EVAL_04_a_marker_after_the_full_stop_belongs_to_the_sentence_before_it() -> None:
    from aletheia_qa.judge.judge import cited_sentences

    answer = "The hose leaks. [1] The fix is free. [2][3] Nothing else."
    assert cited_sentences(answer) == [("The hose leaks.", [1]), ("The fix is free.", [2, 3])]
