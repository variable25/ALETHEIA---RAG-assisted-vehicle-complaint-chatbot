"""MistralChat (NFR-PORT-02) and LangfuseTracer (FR-OBS-01, NFR-AVL-02). Mocked HTTP only: no paid calls."""

from __future__ import annotations

import base64
import datetime
import json
import logging
from typing import Any

import httpx
import pytest
from aletheia_model import (
    Chunk,
    Completion,
    LangfuseTracer,
    LLMClient,
    LLMInvalidOutputError,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
    MistralChat,
    ProviderNotConfiguredError,
    default_price_table,
)
from aletheia_model.types import Usage
from pydantic import BaseModel

MESSAGES = [Message(role="system", content="s"), Message(role="user", content="hi")]
KEY = "mistral-test-key-123"


def sse(*events: dict[str, Any] | str) -> str:
    lines = [f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in events]
    return "".join(lines)


def chat(handler: Any, **kwargs: Any) -> MistralChat:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return MistralChat(api_key=kwargs.pop("api_key", KEY), client=client, **kwargs)


# --- MistralChat ------------------------------------------------------------------------------


def test_NFR_PORT_02_without_a_key_the_adapter_refuses_to_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(ProviderNotConfiguredError):
        MistralChat(api_key="")


def test_NFR_PORT_02_the_key_is_sent_only_in_the_header_and_never_shown() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=sse({"choices": [{"delta": {"content": "Hi"}}]}, "[DONE]"))

    provider = chat(handler)
    list(provider.stream(MESSAGES, 100, 0.2))

    request = seen[0]
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in request.content.decode() and KEY not in str(request.url)
    assert KEY not in repr(provider)
    assert request.url.host == "api.mistral.ai"


def test_NFR_PORT_02_stream_yields_text_then_a_final_chunk_with_usage() -> None:
    body = sse(
        {"choices": [{"delta": {"content": "The brake "}}]},
        {"choices": [{"delta": {"content": "hose [1]."}}]},
        {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 18}},
        "[DONE]",
    )
    provider = chat(lambda request: httpx.Response(200, text=body))

    chunks = list(provider.stream(MESSAGES, 600, 0.2))

    assert [c.text for c in chunks[:-1]] == ["The brake ", "hose [1]."]
    assert chunks[-1].done is True and chunks[-1].usage == Usage(input_tokens=120, output_tokens=18)


def test_NFR_PORT_02_the_request_carries_model_limits_and_messages() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, text=sse("[DONE]"))

    list(chat(handler, model="mistral-small-latest").stream(MESSAGES, 600, 0.2))

    assert captured["model"] == "mistral-small-latest" and captured["stream"] is True
    assert (captured["max_tokens"], captured["temperature"]) == (600, 0.2)
    assert captured["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]


def test_NFR_PORT_02_closing_the_stream_stops_reading() -> None:
    body = sse(*({"choices": [{"delta": {"content": f"w{i} "}}]} for i in range(50)), "[DONE]")
    provider = chat(lambda request: httpx.Response(200, text=body))
    stream = provider.stream(MESSAGES, 100, 0.2)
    assert next(stream).text == "w0 "
    stream.close()  # Stop: must not raise and must not need the rest of the body


@pytest.mark.parametrize(
    ("status", "retryable"), [(429, True), (500, True), (503, True), (400, False), (401, False)]
)
def test_NFR_AVL_02_http_errors_become_unavailable_with_the_retry_flag(status: int, retryable: bool) -> None:
    provider = chat(lambda request: httpx.Response(status, json={"message": "secret prompt echo"}))
    with pytest.raises(LLMUnavailableError) as caught:
        list(provider.stream(MESSAGES, 100, 0.2))
    assert caught.value.status_code == status and caught.value.retryable is retryable
    assert "secret prompt echo" not in str(caught.value)


def test_NFR_AVL_02_timeouts_and_connection_errors_are_mapped() -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMTimeoutError):
        list(chat(slow).stream(MESSAGES, 100, 0.2))
    with pytest.raises(LLMUnavailableError):
        list(chat(down).stream(MESSAGES, 100, 0.2))
    with pytest.raises(LLMTimeoutError):
        chat(slow).complete(MESSAGES)
    with pytest.raises(LLMUnavailableError):
        chat(down).complete(MESSAGES)


def test_NFR_AVL_02_a_stream_that_ends_without_done_or_with_garbage_is_an_error() -> None:
    with pytest.raises(LLMUnavailableError):
        list(
            chat(lambda r: httpx.Response(200, text=sse({"choices": [{"delta": {"content": "x"}}]}))).stream(
                MESSAGES, 1, 0
            )
        )
    with pytest.raises(LLMUnavailableError):
        list(chat(lambda r: httpx.Response(200, text="data: {not json\n\n")).stream(MESSAGES, 1, 0))


def test_NFR_PORT_02_complete_returns_text_and_usage() -> None:
    reply = {
        "choices": [{"message": {"content": "Hello"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }
    completion = chat(lambda r: httpx.Response(200, json=reply)).complete(MESSAGES)
    assert completion.text == "Hello" and completion.usage == Usage(input_tokens=10, output_tokens=2)
    assert completion.model_id == "mistral-small-latest"


class Answer(BaseModel):
    value: int


def test_NFR_PORT_02_structured_output_uses_json_mode_and_is_validated() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"value": 7}'}}]})

    completion = chat(handler).complete(MESSAGES, Answer)
    assert seen["response_format"] == {"type": "json_object"}
    assert isinstance(completion.parsed, Answer) and completion.parsed.value == 7
    with pytest.raises(LLMInvalidOutputError):
        chat(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "no json"}}]})).complete(
            MESSAGES, Answer
        )


def test_NFR_PORT_02_cost_is_priced_for_the_default_model() -> None:
    prices = default_price_table()
    cost = prices.cost("mistral-small-latest", Usage(input_tokens=1000, output_tokens=1000))
    assert cost > 0  # a paid model is never counted as free (the spend cap relies on it)


# --- LangfuseTracer ---------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = datetime.datetime(2026, 12, 2, 10, 0, tzinfo=datetime.UTC)

    def __call__(self) -> datetime.datetime:
        self.now += datetime.timedelta(milliseconds=50)
        return self.now


class Langfuse:
    """A fake ingestion endpoint that can be taken offline."""

    def __init__(self) -> None:
        self.batches: list[list[dict[str, Any]]] = []
        self.headers: list[httpx.Headers] = []
        self.status = 207
        self.offline = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.offline:
            raise httpx.ConnectError("offline", request=request)
        self.headers.append(request.headers)
        if self.status in (200, 201, 207):
            self.batches.append(json.loads(request.content)["batch"])
        return httpx.Response(self.status, json={"successes": [], "errors": []})

    @property
    def events(self) -> list[dict[str, Any]]:
        return [e for batch in self.batches for e in batch]


def tracer(server: Langfuse, trace: str = "trace-1", **kwargs: Any) -> LangfuseTracer:
    return LangfuseTracer(
        "pk-lf-test",
        "sk-lf-test-secret",
        "https://cloud.langfuse.com",
        trace_id=lambda: trace,
        client=httpx.Client(transport=httpx.MockTransport(server)),
        clock=Clock(),
        start_thread=False,
        **kwargs,
    )


def test_FR_OBS_01_a_span_becomes_an_observation_of_the_request_trace() -> None:
    server = Langfuse()
    t = tracer(server)
    with t.span("llm.embed") as span:
        span.set_attribute("count", 2)
    assert t.flush() is True

    kinds = [e["type"] for e in server.events]
    assert kinds == ["trace-create", "span-create"]
    span_event = server.events[1]["body"]
    assert span_event["traceId"] == "trace-1" and span_event["name"] == "llm.embed"
    assert span_event["metadata"]["count"] == 2
    assert span_event["startTime"] < span_event["endTime"]


def test_FR_OBS_01_a_trace_is_created_once_per_trace_id() -> None:
    server = Langfuse()
    t = tracer(server)
    for _ in range(3):
        with t.span("llm.stream"):
            pass
    t.flush()
    assert [e["type"] for e in server.events].count("trace-create") == 1


def test_FR_OBS_02_a_model_span_is_a_generation_with_tokens_and_cost() -> None:
    server = Langfuse()
    t = tracer(server)
    with t.span("llm.stream") as span:
        span.set_attribute("model", "mistral-small-latest")
        span.set_attribute("input_tokens", 120)
        span.set_attribute("output_tokens", 30)
        span.set_attribute("cost_eur", 0.0021)
    t.flush()
    generation = next(e for e in server.events if e["type"] == "generation-create")["body"]
    assert generation["model"] == "mistral-small-latest"
    assert generation["usage"] == {"input": 120, "output": 30, "unit": "TOKENS"}
    assert generation["costDetails"] == {"total": 0.0021}


def test_FR_OBS_01_decimals_and_errors_are_recorded_safely() -> None:
    from decimal import Decimal

    server = Langfuse()
    t = tracer(server)
    with pytest.raises(ValueError), t.span("llm.complete") as span:
        span.set_attribute("cost_eur", Decimal("0.0100"))
        raise ValueError("boom")
    t.flush()
    body = next(e for e in server.events if e["type"] == "span-create")["body"]
    assert body["metadata"]["cost_eur"] == 0.01 and body["metadata"]["status"] == "error"
    assert body["level"] == "ERROR"
    assert "boom" not in json.dumps(server.events)  # only the error class is kept


def test_FR_FB_03_a_score_attaches_to_the_trace() -> None:
    server = Langfuse()
    t = tracer(server)
    t.score("trace-9", "user_feedback", 0.0)
    t.flush()
    score = next(e for e in server.events if e["type"] == "score-create")["body"]
    assert (score["traceId"], score["name"], score["value"]) == ("trace-9", "user_feedback", 0.0)
    assert any(e["type"] == "trace-create" and e["body"]["id"] == "trace-9" for e in server.events)


def test_NFR_SEC_01_keys_go_only_in_the_basic_auth_header() -> None:
    server = Langfuse()
    t = tracer(server)
    with t.span("x"):
        pass
    t.flush()
    token = server.headers[0]["authorization"].removeprefix("Basic ")
    assert base64.b64decode(token).decode() == "pk-lf-test:sk-lf-test-secret"
    assert "sk-lf-test-secret" not in json.dumps(server.events)


def test_NFR_AVL_02_when_langfuse_is_down_events_are_kept_and_sent_later() -> None:
    server = Langfuse()
    server.offline = True
    t = tracer(server)
    for _ in range(5):
        with t.span("llm.embed"):
            pass
    assert t.flush() is False
    pending = t.pending
    assert pending == 6  # 1 trace + 5 spans, none lost

    server.offline = False
    assert t.flush() is True
    assert t.pending == 0
    assert [e["type"] for e in server.events].count("span-create") == 5
    assert server.events[0]["type"] == "trace-create"  # order kept


def test_NFR_AVL_02_the_buffer_holds_1000_then_drops_the_oldest_with_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = Langfuse()
    server.offline = True
    t = tracer(server, max_buffer=1000)
    with caplog.at_level(logging.WARNING):
        for i in range(1200):
            t.score(f"t{i}", "s", 1.0)
    assert t.pending == 1000
    assert len([r for r in caplog.records if r.getMessage() == "langfuse_buffer_full_oldest_dropped"]) == 1

    server.offline = False
    t.flush()
    names = {e["body"]["traceId"] for e in server.events if e["type"] == "score-create"}
    assert "t1199" in names and "t0" not in names  # the newest survived


def test_NFR_AVL_02_a_rejected_batch_is_dropped_not_retried_forever() -> None:
    server = Langfuse()
    server.status = 401
    t = tracer(server)
    with t.span("x"):
        pass
    assert t.flush() is True and t.pending == 0


def test_NFR_AVL_02_a_server_error_keeps_the_events() -> None:
    server = Langfuse()
    server.status = 503
    t = tracer(server)
    with t.span("x"):
        pass
    assert t.flush() is False and t.pending == 2


def test_FR_OBS_01_the_background_thread_sends_without_a_manual_flush() -> None:
    server = Langfuse()
    t = LangfuseTracer(
        "pk",
        "sk",
        "https://cloud.langfuse.com",
        trace_id=lambda: "bg",
        client=httpx.Client(transport=httpx.MockTransport(server)),
        flush_interval=0.01,
    )
    with t.span("x"):
        pass
    for _ in range(100):
        if server.events:
            break
        import time

        time.sleep(0.02)
    t.close()
    assert [e["type"] for e in server.events][:2] == ["trace-create", "span-create"]


def test_FR_OBS_01_without_a_trace_id_spans_still_have_a_name() -> None:
    server = Langfuse()
    t = LangfuseTracer(
        "pk",
        "sk",
        "https://x",
        trace_id=lambda: "",
        client=httpx.Client(transport=httpx.MockTransport(server)),
        start_thread=False,
    )
    with t.span("x"):
        pass
    t.flush()
    assert next(e for e in server.events if e["type"] == "span-create")["body"]["traceId"] == "no-trace"


# --- D-38: Langfuse gets metadata only, never text ------------------------------------------------

QUESTION = "Which recall covers the Tesla Model Y 2022 windshield wipers?"
ANSWER = "Recall 22V702000 covers the visibility problem of the Tesla Model Y [1]."
TRANSLATION = "Welcher Rueckruf betrifft den Tesla Model Y 2022?"
SOURCE_TEXT = "NARRATIVE: THE CONTACT OWNS A 2022 TESLA MODEL Y AND THE CAMERA WAS BLURRED"
SECRETS = (QUESTION, ANSWER, TRANSLATION, SOURCE_TEXT, "system prompt text")


class _Chat:
    model_id = "fake-chat"

    def stream(self, messages: list[Message], max_tokens: int, temperature: float) -> Any:
        yield Chunk(text=ANSWER[:20])
        yield Chunk(text=ANSWER[20:])
        yield Chunk(text="", usage=Usage(input_tokens=90, output_tokens=25), done=True)

    def complete(self, messages: list[Message], schema: type[BaseModel] | None = None) -> Completion:
        return Completion(
            text=TRANSLATION, usage=Usage(input_tokens=40, output_tokens=12), model_id="fake-chat"
        )


async def test_D_38_a_full_chat_call_sends_no_question_answer_prompt_translation_or_source_text() -> None:
    server = Langfuse()
    t = tracer(server)
    llm = LLMClient(chat=_Chat(), tracer=t)  # type: ignore[arg-type]
    messages = [
        Message(role="system", content="system prompt text"),
        Message(role="user", content=f"{SOURCE_TEXT}\n\n{QUESTION}"),
    ]
    async for _ in llm.stream(messages, 200, 0.2):
        pass
    await llm.acomplete([Message(role="user", content=QUESTION)])
    t.score("trace-1", "user_feedback", 1.0)
    assert t.flush() is True

    payload = json.dumps(server.batches, ensure_ascii=False)
    for text in SECRETS:
        assert text not in payload
    generations = [e["body"] for e in server.events if e["type"] == "generation-create"]
    assert len(generations) == 2
    assert generations[0]["usage"] == {"input": 90, "output": 25, "unit": "TOKENS"}
    for event in server.events:  # no input / output / comment field anywhere
        assert not {"input", "output", "comment", "inputText", "outputText"} & set(event["body"])


def test_D_38_text_in_span_attributes_is_dropped_and_allowed_values_are_cut_short() -> None:
    server = Langfuse()
    t = tracer(server)
    with t.span("llm.stream") as span:
        span.set_attribute("input", QUESTION)
        span.set_attribute("output", ANSWER)
        span.set_attribute("prompt", "system prompt text")
        span.set_attribute("question", QUESTION)
        span.set_attribute("source_text", SOURCE_TEXT)
        span.set_attribute("translation", TRANSLATION)
        span.set_attribute("model", "x" * 500)  # an allowed key still cannot carry long text
        span.set_attribute("record_ids", ["recall:22V702000", "complaint:11509980"])
        span.set_attribute("flags", ["sentence_removed"])
        span.set_attribute("input_tokens", 7)
    t.flush()
    metadata = next(e for e in server.events if e["type"] == "generation-create")["body"]["metadata"]
    assert set(metadata) == {"model", "record_ids", "flags", "input_tokens"}
    assert len(metadata["model"]) <= 80
    assert metadata["record_ids"] == ["recall:22V702000", "complaint:11509980"]
    payload = json.dumps(server.events, ensure_ascii=False)
    assert all(text not in payload for text in SECRETS)
