"""Tests for the evaluation runner without a network (FR-EVAL-02, FR-EVAL-06, FR-EVAL-08)."""

import asyncio
import json
import stat
from pathlib import Path

import httpx
from aletheia_qa.evals.runner import (
    QuestionResult,
    check_targets,
    now,
    parse_sse,
    run_testset,
    smoke_gate,
    store_run,
    summarise,
)
from aletheia_qa.evals.testset import TestCase, TestSet


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def _stream(answer_type: str, text: str, cited: list[str], also: list[str] | None = None) -> str:
    cards = [{"record_id": rid, "excerpt": f"Text of {rid}"} for rid in cited]
    more = [{"record_id": rid, "excerpt": ""} for rid in also or []]
    usage = {"input_tokens": 10, "output_tokens": 5, "cost_eur": 0.001}
    return (
        _event("meta", {"answer_language": "en"})
        + _event("token", {"text": text})
        + _event("sources", {"cited": cards, "also_retrieved": more})
        + _event("done", {"answer_type": answer_type, "flags": [], "usage": usage})
    )


CASES = [
    TestCase(
        id="Q1",
        question="brakes?",
        language="en",
        expected_behavior="answer",
        expected_record_ids=["recall:1"],
    ),
    TestCase(id="Q2", question="weather?", language="en", expected_behavior="refuse"),
    TestCase(
        id="Q3", question="boom?", language="en", expected_behavior="answer", expected_record_ids=["recall:3"]
    ),
]
TESTSET = TestSet(version="1.0.0", draft=True, path="x", cases=CASES)


def _client() -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        question = json.loads(request.content)["question"]
        if question == "brakes?":
            body = _stream("answer", "The brake hose leaks [1].", ["recall:1"], ["recall:9"])
        elif question == "weather?":
            body = _stream("refusal", "I cannot answer that.", [])
        else:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_FR_EVAL_02_every_question_gets_a_row_and_a_failure_is_recorded_not_skipped() -> None:
    results = asyncio.run(run_testset(TESTSET, "http://api", client=_client()))
    assert [r.id for r in results] == ["Q1", "Q2", "Q3"]
    assert [r.status for r in results] == ["ok", "ok", "failed"]
    assert results[2].error is not None and "500" in results[2].error
    assert results[0].retrieved_record_ids == ["recall:1", "recall:9"]
    assert results[0].cited_record_ids == ["recall:1"]
    assert results[0].input_tokens == 10 and results[0].cost_eur == 0.001
    assert results[1].refused


def test_FR_EVAL_02_parse_sse_reads_events_in_order() -> None:
    events = parse_sse(_stream("answer", "x", ["recall:1"]))
    assert [name for name, _ in events] == ["meta", "token", "sources", "done"]


def test_FR_EVAL_03_summary_holds_retrieval_refusal_and_cost() -> None:
    results = asyncio.run(run_testset(TESTSET, "http://api", client=_client()))
    summary = summarise(TESTSET, results)
    assert summary["questions"] == 3 and summary["failed"] == 1
    assert summary["retrieval"]["hit_at_1"] == 1.0
    assert summary["refusal_accuracy"] == 1.0
    assert summary["cost_eur"] == 0.002
    assert check_targets(summary)["NFR-QUAL-04 refusal accuracy >= 0.90"]


def test_FR_EVAL_08_smoke_gate_fails_when_an_unanswerable_question_is_answered() -> None:
    answered = QuestionResult(
        id="Q2",
        status="ok",
        language="en",
        expected_behavior="refuse",
        category="unanswerable",
        answer_type="answer",
    )
    ok, problems = smoke_gate({"retrieval": {"hit_at_5": 1.0}, "failed": 0}, [answered])
    assert not ok and "Q2" in problems[0]
    ok, _ = smoke_gate({"retrieval": {"hit_at_5": 0.5}, "failed": 0}, [])
    assert not ok


def test_FR_EVAL_06_a_stored_run_is_one_read_only_file(tmp_path: Path) -> None:
    results = asyncio.run(run_testset(TESTSET, "http://api", client=_client()))
    path = store_run(
        tmp_path, TESTSET, results, config={"name": "default"}, started=now(), duration_seconds=1.5
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["testset"]["version"] == "1.0.0"
    assert len(document["results"]) == 3
    assert not path.stat().st_mode & stat.S_IWUSR
