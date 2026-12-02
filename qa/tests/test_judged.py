"""Judge-based run metrics with a fake judge (FR-EVAL-04, FR-EVAL-05)."""

import json

from aletheia_qa.evals.judged import judge_results, relevance, unknown_with_full_text
from aletheia_qa.evals.runner import QuestionResult, check_targets


def _answer(answer: str, sources: dict[str, str]) -> QuestionResult:
    return QuestionResult(
        id="Q1",
        status="ok",
        language="en",
        expected_behavior="answer",
        category="factual",
        question="What leaks?",
        answer=answer,
        answer_type="answer",
        source_texts=list(sources.values()),
        source_by_n=sources,
    )


def _fake(reply_for: dict[str, str]):
    def complete(prompt: str) -> str:
        for key, reply in reply_for.items():
            if key in prompt:
                return reply
        return "no idea"

    return complete


def test_FR_EVAL_04_judge_results_average_faithfulness_precision_and_relevance() -> None:
    row = _answer("The hose leaks [1]. The fix is free [2].", {"1": "hose leak", "2": "free repair"})
    complete = _fake(
        {
            "address what the question": json.dumps({"relevant": True}),
            "List how many claims": json.dumps({"claims": 4, "supported": 3}),
            "hose leaks": json.dumps({"supported": True}),
            "fix is free": json.dumps({"supported": False}),
        }
    )
    out = judge_results(complete, [row])
    assert out["faithfulness"] == 0.75
    assert out["citation_precision"] == 0.5
    assert out["answer_relevance"] == 1.0
    assert row.judge_scores["faithfulness"] == 0.75


def test_FR_EVAL_05_an_unclear_judge_reply_is_counted_not_guessed() -> None:
    row = _answer("The hose leaks [1].", {"1": "hose leak"})
    out = judge_results(_fake({}), [row])
    assert out["faithfulness"] is None and out["unclear_verdicts"] >= 2
    assert relevance(_fake({}), "q", "a") is None


def test_NFR_QUAL_01_judge_targets_appear_only_when_a_judge_ran() -> None:
    base = {
        "ok": 1,
        "retrieval": {"hit_at_5": 1.0, "mrr": 1.0},
        "refusal_accuracy": 1.0,
        "false_refusal_rate": 0.0,
        "unknown_identifiers": {},
        "language_gap_points": None,
        "injection_followed": [],
    }
    assert not any("QUAL-01" in k for k in check_targets(base))
    targets = check_targets({**base, "judge": {"faithfulness": 0.9, "citation_precision": 0.85}})
    assert (
        targets["NFR-QUAL-01 faithfulness >= 0.85"] and not targets["NFR-QUAL-03 citation precision >= 0.90"]
    )


def test_FR_EVAL_04_with_a_record_fetcher_the_full_record_text_is_what_the_judge_sees() -> None:
    row = _answer("The hose leaks [1].", {"1": "recall:1 short card"})
    seen: list[str] = []

    def complete(prompt: str) -> str:
        seen.append(prompt)
        return json.dumps({"supported": True, "claims": 1, "relevant": True})

    judge_results(complete, [row], lambda record_id: f"FULL TEXT OF {record_id}")
    assert any("FULL TEXT OF recall:1" in p for p in seen)
    assert not any("short card" in p for p in seen)


def test_NFR_QUAL_05_identifier_found_only_in_full_record_text_is_not_unknown() -> None:
    row = _answer("Campaign 22V702000 covers it [1].", {"1": "11509980 Hose leak"})
    assert unknown_with_full_text([row], lambda _id: "narrative mentions 22V702000 later") == {}
    assert unknown_with_full_text([row], lambda _id: "") == {"Q1": ["22V702000"]}
