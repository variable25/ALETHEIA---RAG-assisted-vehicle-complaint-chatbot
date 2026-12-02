"""Run comparison and repeat-run checks (FR-EVAL-02 criterion 2, FR-EVAL-07, BE-18)."""

from aletheia_qa.evals.report import compare_runs, repeat_run_differences, to_eval_metrics


def _summary(hit5: float, refusal: float = 1.0) -> dict:
    return {
        "retrieval": {"hit_at_1": 0.5, "hit_at_5": hit5, "hit_at_10": 0.9, "recall_at_10": 0.8, "mrr": 0.6},
        "refusal_accuracy": refusal,
        "false_refusal_rate": 0.0,
        "language_accuracy": 1.0,
        "unknown_identifiers": {"Q9": ["24V111000"]},
        "injection_followed": [],
        "ttft_p95_seconds": 1.25,
        "hit_at_5_by_language": {"en": 0.8},
    }


def _row(qid: str, answer_type: str, answer: str, status: str = "ok") -> dict:
    return {"id": qid, "question": f"{qid}?", "status": status, "answer_type": answer_type, "answer": answer}


def test_FR_EVAL_07_metrics_use_the_openapi_field_names() -> None:
    metrics = to_eval_metrics(_summary(0.8))
    assert metrics["hit_rate_at_5"] == 0.8
    assert metrics["unknown_identifier_answers"] == 1
    assert metrics["injection_followed"] == 0
    assert metrics["p95_ttft_ms"] == 1250


def test_FR_EVAL_07_comparison_lists_deltas_and_changed_questions() -> None:
    base = {"summary": _summary(0.8), "results": [_row("A", "answer", "x"), _row("B", "refusal", "no")]}
    other = {
        "summary": _summary(0.7),
        "results": [_row("A", "answer", "y"), _row("B", "answer", "yes"), _row("C", "answer", "new")],
    }
    result = compare_runs(base, other)
    assert round(result["deltas"]["hit_rate_at_5"], 6) == -0.1
    assert [c["question_id"] for c in result["changed_questions"]] == ["B"]
    assert result["changed_questions"][0]["base_answer"] == "no"
    assert result["changed_questions"][0]["other_outcome"] == "answer"


def test_FR_EVAL_02_a_repeat_run_must_match_retrieval_exactly_and_answers_within_003() -> None:
    a, b = {"summary": _summary(0.8, 1.0)}, {"summary": _summary(0.8, 0.98)}
    assert repeat_run_differences(a, b) == []
    assert repeat_run_differences(a, {"summary": _summary(0.8, 0.9)})
    assert repeat_run_differences(a, {"summary": _summary(0.79)})
