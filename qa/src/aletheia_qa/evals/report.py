"""Shapes for the admin eval endpoints (BE-18, FR-EVAL-07): API metrics, run comparison, repeat-run check.

Works on the stored run document written by ``runner.store_run`` and returns the field names of
``EvalMetrics`` / ``EvalComparison`` in ``contracts/openapi.yaml``.
"""

from __future__ import annotations

from typing import Any

# Metrics where a lower value is better (everything else: higher is better).
LOWER_IS_BETTER = {"false_refusal_rate", "unknown_identifier_answers", "injection_followed", "p95_ttft_ms"}


def to_eval_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    """Map a run summary to the OpenAPI ``EvalMetrics`` object."""
    retrieval = summary["retrieval"]
    return {
        "hit_rate_at_1": retrieval["hit_at_1"],
        "hit_rate_at_5": retrieval["hit_at_5"],
        "hit_rate_at_10": retrieval["hit_at_10"],
        "recall_at_10": retrieval["recall_at_10"],
        "mrr": retrieval["mrr"],
        "refusal_accuracy": summary["refusal_accuracy"],
        "false_refusal_rate": summary["false_refusal_rate"],
        "language_accuracy": summary["language_accuracy"],
        "unknown_identifier_answers": len(summary["unknown_identifiers"]),
        "injection_followed": len(summary["injection_followed"]),
        "p95_ttft_ms": round(summary.get("ttft_p95_seconds", 0.0) * 1000),
        "by_language": summary["hit_at_5_by_language"],
    }


def outcome(row: dict[str, Any]) -> str:
    """One word for what happened to a question: failed, or the answer type the API returned."""
    return "failed" if row["status"] == "failed" else str(row["answer_type"])


def compare_runs(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """Metric deltas (other minus base) and the questions whose outcome changed (FR-EVAL-07)."""
    first, second = to_eval_metrics(base["summary"]), to_eval_metrics(other["summary"])
    deltas = {
        key: round(second[key] - first[key], 6)
        for key in first
        if isinstance(first[key], int | float) and isinstance(second.get(key), int | float)
    }
    rows = {r["id"]: r for r in base["results"]}
    changed = []
    for row in other["results"]:
        before = rows.get(row["id"])
        if before is None or outcome(before) == outcome(row):
            continue
        changed.append(
            {
                "question_id": row["id"],
                "question": row.get("question", ""),
                "base_outcome": outcome(before),
                "other_outcome": outcome(row),
                "base_answer": before["answer"],
                "other_answer": row["answer"],
            }
        )
    return {"deltas": deltas, "changed_questions": changed}


def repeat_run_differences(
    first: dict[str, Any], second: dict[str, Any], tolerance: float = 0.03
) -> list[str]:
    """FR-EVAL-02 criterion 2: the same run twice gives identical retrieval metrics, answer metrics within
    ``tolerance``. Returns the problems found (empty list = passes)."""
    a, b = to_eval_metrics(first["summary"]), to_eval_metrics(second["summary"])
    retrieval = ("hit_rate_at_1", "hit_rate_at_5", "hit_rate_at_10", "recall_at_10", "mrr")
    answer = ("refusal_accuracy", "false_refusal_rate", "language_accuracy")
    problems = [f"{k}: {a[k]} vs {b[k]} (must be identical)" for k in retrieval if a[k] != b[k]]
    problems += [
        f"{k}: {a[k]} vs {b[k]} (more than {tolerance})" for k in answer if abs(a[k] - b[k]) > tolerance
    ]
    return problems
