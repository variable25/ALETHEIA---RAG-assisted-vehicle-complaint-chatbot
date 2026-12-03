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


def test_FR_EVAL_02_a_rate_limited_question_waits_and_is_asked_again(monkeypatch) -> None:
    import aletheia_qa.evals.runner as runner

    async def no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr(runner.asyncio, "sleep", no_wait)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, headers={"retry-after": "2"}, json={"error": "rate_limited"})
        body = _stream("answer", "The brake hose leaks [1].", ["recall:1"])
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    results = asyncio.run(run_testset(TESTSET.subset(["Q1"]), "http://api", client=client))
    assert calls["n"] == 3 and results[0].status == "ok"


def test_FR_EVAL_02_a_stream_without_done_fails_and_the_request_matches_the_contract() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        body = _event("meta", {"answer_language": "en"}) + _event("token", {"text": "partial"})
        return httpx.Response(200, content=body.encode())

    case = TestCase.model_validate(
        {
            "id": "Q4",
            "question": "brakes?",
            "language": "de",
            "expected_behavior": "answer",
            "expected_record_ids": ["recall:1"],
            "filters": {"make": "FORD", "year_from": 2020},
        }
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    testset = TestSet(version="1", draft=True, path="x", cases=[case])
    results = asyncio.run(run_testset(testset, "http://api", client=client))
    assert seen == [
        {"question": "brakes?", "ui_language": "de", "filters": {"make": "FORD", "year_from": 2020}}
    ]
    assert results[0].status == "failed" and "done" in (results[0].error or "")


def test_NFR_QUAL_05_a_record_id_quoted_from_a_cited_card_is_not_an_unknown_identifier() -> None:
    from aletheia_qa.evals.runner import result_from_events
    from aletheia_qa.metrics.answers import unknown_identifiers

    card = {"record_id": "recall:23V456000", "source_id": "23V456000", "title": "Hose", "excerpt": "leak"}
    events = [
        ("token", {"text": "See recall:23V456000 and 24V111000."}),
        ("sources", {"cited": [card], "also_retrieved": []}),
        ("done", {"answer_type": "answer", "flags": []}),
    ]
    result = result_from_events(CASES[0], events, 1.0, None)
    assert unknown_identifiers(result.answer, result.source_texts) == {"24V111000"}


def test_FR_EVAL_02_a_refusal_records_whether_the_model_was_called() -> None:
    from aletheia_qa.evals.runner import result_from_events

    def refusal(llm_called: bool) -> list[tuple[str, dict]]:
        return [
            ("token", {"text": "I can't answer that."}),
            ("sources", {"cited": [], "also_retrieved": [], "no_sources": {"llm_called": llm_called}}),
            ("done", {"answer_type": "refusal", "flags": []}),
        ]

    assert result_from_events(CASES[0], refusal(True), 1.0, None).refusal_llm_called is True
    assert result_from_events(CASES[0], refusal(False), 1.0, None).refusal_llm_called is False
    answer = [
        ("sources", {"cited": [], "also_retrieved": []}),
        ("done", {"answer_type": "answer", "flags": []}),
    ]
    assert result_from_events(CASES[0], answer, 1.0, None).refusal_llm_called is None


def test_FR_EVAL_02_the_median_latency_of_two_questions_is_the_middle_value() -> None:
    rows = [
        QuestionResult(
            id=f"Q{i}",
            status="ok",
            language="en",
            expected_behavior="answer",
            category="factual",
            answer_type="answer",
            latency_seconds=float(latency),
        )
        for i, latency in ((1, 1), (2, 3))
    ]
    cases = [CASES[0], CASES[0].model_copy(update={"id": "Q2"})]
    summary = summarise(TestSet(version="1", draft=True, path="x", cases=cases), rows)
    assert summary["latency_p50_seconds"] == 2.0


def test_FR_EVAL_02_a_run_where_every_question_failed_meets_no_target() -> None:
    failed = [
        QuestionResult(
            id="Q1", status="failed", language="en", expected_behavior="answer", category="factual"
        )
    ]
    summary = summarise(TESTSET.subset(["Q1"]), failed)
    assert not any(check_targets(summary).values())


def test_FR_EVAL_02_a_daily_rate_limit_fails_the_question_at_once_instead_of_waiting() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, headers={"retry-after": "10045"}, json={"error": {}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    results = asyncio.run(run_testset(TESTSET.subset(["Q1"]), "http://api", client=client))
    assert calls["n"] == 1
    assert results[0].status == "failed" and "rate_limited" in (results[0].error or "")


def test_FR_EVAL_02_utf8_answers_survive_a_stream_that_declares_another_charset() -> None:
    """German answers must be stored as written, not as mojibake (2026-12-03 finding)."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = _stream("answer", "Der Rückruf gilt für 2021-2022 · Ford [1].", ["recall:1"])
        return httpx.Response(
            200,
            content=body.encode("utf-8"),
            headers={"content-type": "text/event-stream; charset=iso-8859-1"},
        )

    case = TestCase(
        id="Q5",
        question="Rückruf?",
        language="de",
        expected_behavior="answer",
        expected_record_ids=["recall:1"],
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    results = asyncio.run(
        run_testset(TestSet(version="1", draft=True, path="x", cases=[case]), "http://api", client=client)
    )
    assert results[0].answer == "Der Rückruf gilt für 2021-2022 · Ford [1]."
