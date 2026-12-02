"""LLMClient tests with fake providers, fake tracer and injected sleep/jitter (no network)."""

import asyncio
import logging
import threading
import time
from collections.abc import Callable, Iterator
from decimal import Decimal
from types import TracebackType

import pytest
from aletheia_model import (
    ChatProvider,
    Chunk,
    Completion,
    LLMClient,
    LLMError,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
    ModelPrice,
    PriceTable,
    ProviderNotConfiguredError,
    Usage,
)
from pydantic import BaseModel

MESSAGES = [Message(role="user", content="hi")]
USAGE = Usage(input_tokens=1000, output_tokens=2000)
PRICES = PriceTable(
    {"fake-chat": ModelPrice(input_per_1k=Decimal("0.0001"), output_per_1k=Decimal("0.0003"))}
)
EXPECTED_COST = Decimal("0.0007")


# -- fakes ----------------------------------------------------------------------------------------


class FakeSpan:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attrs: dict[str, object] = {}
        self.ended = False

    def set_attribute(self, key: str, value: object) -> None:
        self.attrs[key] = value

    def __enter__(self) -> "FakeSpan":
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.ended = True


class FakeTracer:
    def __init__(self) -> None:
        self.spans: list[FakeSpan] = []
        self.scores: list[tuple[str, str, float]] = []

    def span(self, name: str) -> FakeSpan:
        span = FakeSpan(name)
        self.spans.append(span)
        return span

    def score(self, trace_id: str, name: str, value: float) -> None:
        self.scores.append((trace_id, name, value))


Step = Callable[[], Iterator[Chunk]]


def tokens(*texts: str, usage: Usage = USAGE) -> list[Chunk]:
    return [*(Chunk(text=t) for t in texts), Chunk(text="", usage=usage, done=True)]


class FakeChat:
    """Scripted ChatProvider: each stream()/complete() call consumes the next script entry."""

    model_id = "fake-chat"

    def __init__(self, *script: object) -> None:
        self.script = list(script)
        self.stream_calls = 0
        self.complete_calls = 0
        self.closed = threading.Event()  # set when a streamed iterator is closed

    def stream(self, messages: list[Message], max_tokens: int, temperature: float) -> Iterator[Chunk]:
        self.stream_calls += 1
        entry = self.script.pop(0)
        if isinstance(entry, BaseException):
            raise entry
        return self._gen(entry)

    def _gen(self, entry: object) -> Iterator[Chunk]:
        try:
            if callable(entry):
                yield from entry()
            else:
                for item in entry:
                    if isinstance(item, BaseException):
                        raise item
                    if isinstance(item, float):
                        time.sleep(item)
                        continue
                    yield item
        finally:
            self.closed.set()

    def complete(self, messages: list[Message], schema: type[BaseModel] | None = None) -> Completion:
        self.complete_calls += 1
        entry = self.script.pop(0)
        if isinstance(entry, BaseException):
            raise entry
        if callable(entry):
            return entry()
        assert isinstance(entry, Completion)
        return entry


def completion(text: str = "ok") -> Completion:
    return Completion(text=text, usage=USAGE, model_id="fake-chat")


def retryable(status: int = 429) -> LLMUnavailableError:
    return LLMUnavailableError("busy", status_code=status, retryable=True)


class Recorder:
    """Injected async sleep + jitter so tests are instant and deterministic."""

    def __init__(self) -> None:
        self.sleeps: list[float] = []
        self.jitter_args: list[tuple[float, float]] = []

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)

    def sync_sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)

    def jitter(self, low: float, high: float) -> float:
        self.jitter_args.append((low, high))
        return 1.5


def make_client(
    chat: ChatProvider,
    rec: Recorder | None = None,
    tracer: FakeTracer | None = None,
    **kwargs: float,
) -> LLMClient:
    rec = rec or Recorder()
    return LLMClient(
        chat,
        prices=PRICES,
        tracer=tracer,
        sleep=rec.sleep,
        sync_sleep=rec.sync_sleep,
        jitter=rec.jitter,
        **kwargs,
    )


async def collect(client: LLMClient, max_tokens: int = 100, temperature: float = 0.0) -> list[Chunk]:
    return [c async for c in client.stream(MESSAGES, max_tokens, temperature)]


# -- cost -----------------------------------------------------------------------------------------


def test_FR_OBS_02_client_cost_uses_price_table() -> None:
    client = make_client(FakeChat())
    assert client.cost(USAGE) == EXPECTED_COST
    assert client.cost(USAGE, "unknown-model") == Decimal(0)


async def test_FR_OBS_02_stream_final_chunk_carries_usage_and_cost() -> None:
    client = make_client(FakeChat(tokens("Hel", "lo")))
    chunks = await collect(client)

    assert "".join(c.text for c in chunks) == "Hello"
    final = chunks[-1]
    assert final.done and final.usage == USAGE
    assert final.cost_eur == EXPECTED_COST
    assert all(c.cost_eur is None for c in chunks[:-1])


async def test_FR_OBS_02_stream_without_final_chunk_reports_zero_usage() -> None:
    client = make_client(FakeChat([Chunk(text="a")]))
    chunks = await collect(client)
    assert chunks[-1].done and chunks[-1].usage == Usage(input_tokens=0, output_tokens=0)
    assert chunks[-1].cost_eur == Decimal(0)


def test_FR_OBS_02_complete_attaches_cost() -> None:
    result = make_client(FakeChat(completion())).complete(MESSAGES)
    assert result.cost_eur == EXPECTED_COST
    assert result.text == "ok"


async def test_FR_OBS_02_acomplete_attaches_cost() -> None:
    result = await make_client(FakeChat(completion())).acomplete(MESSAGES)
    assert result.cost_eur == EXPECTED_COST


async def test_FR_OBS_02_stream_span_records_model_tokens_cost_latency() -> None:
    tracer = FakeTracer()
    await collect(make_client(FakeChat(tokens("x")), tracer=tracer))

    (span,) = tracer.spans
    assert span.name == "llm.stream"
    assert span.ended
    assert span.attrs["model"] == "fake-chat"
    assert span.attrs["input_tokens"] == 1000
    assert span.attrs["output_tokens"] == 2000
    assert span.attrs["cost_eur"] == EXPECTED_COST
    assert span.attrs["status"] == "ok"
    assert isinstance(span.attrs["latency_ms"], float)


def test_FR_OBS_02_complete_span_records_model_tokens_cost_latency() -> None:
    tracer = FakeTracer()
    make_client(FakeChat(completion()), tracer=tracer).complete(MESSAGES)

    (span,) = tracer.spans
    assert span.name == "llm.complete"
    assert span.ended
    assert (span.attrs["model"], span.attrs["input_tokens"], span.attrs["output_tokens"]) == (
        "fake-chat",
        1000,
        2000,
    )
    assert span.attrs["cost_eur"] == EXPECTED_COST
    assert "latency_ms" in span.attrs


# -- retry (NFR-AVL-02) ----------------------------------------------------------------------------


async def test_NFR_AVL_02_retry_once_on_429() -> None:
    rec = Recorder()
    chat = FakeChat(retryable(429), tokens("ok"))
    chunks = await collect(make_client(chat, rec))

    assert chat.stream_calls == 2
    assert rec.sleeps == [1.5]
    assert rec.jitter_args == [(1.0, 3.0)]  # jittered 1-3 s
    assert "".join(c.text for c in chunks) == "ok"


async def test_NFR_AVL_02_retry_once_on_5xx_then_give_up() -> None:
    rec = Recorder()
    chat = FakeChat(retryable(503), retryable(503), tokens("never"))
    with pytest.raises(LLMUnavailableError) as err:
        await collect(make_client(chat, rec))

    assert chat.stream_calls == 2  # exactly one retry
    assert err.value.status_code == 503
    assert len(rec.sleeps) == 1


async def test_NFR_AVL_02_no_retry_for_non_retryable_error() -> None:
    chat = FakeChat(LLMUnavailableError("bad request", status_code=400, retryable=False), tokens("x"))
    with pytest.raises(LLMUnavailableError):
        await collect(make_client(chat))
    assert chat.stream_calls == 1


async def test_NFR_AVL_02_no_retry_after_first_token() -> None:
    rec = Recorder()
    chat = FakeChat([Chunk(text="partial"), retryable(500)], tokens("never"))
    client = make_client(chat, rec)

    received: list[Chunk] = []
    with pytest.raises(LLMUnavailableError):
        async for chunk in client.stream(MESSAGES, 10, 0.0):
            received.append(chunk)

    assert [c.text for c in received] == ["partial"]
    assert chat.stream_calls == 1
    assert rec.sleeps == []


async def test_NFR_AVL_02_no_retry_when_budget_is_too_small() -> None:
    rec = Recorder()  # jitter returns 1.5 s
    chat = FakeChat(retryable(429), tokens("x"))
    with pytest.raises(LLMUnavailableError):
        await collect(make_client(chat, rec, total_timeout_s=1.0))
    assert chat.stream_calls == 1


async def test_NFR_AVL_02_provider_timeout_is_not_retried() -> None:
    chat = FakeChat(LLMTimeoutError("slow"), tokens("x"))
    with pytest.raises(LLMTimeoutError):
        await collect(make_client(chat))
    assert chat.stream_calls == 1


def test_NFR_AVL_02_complete_retry_once_on_429() -> None:
    rec = Recorder()
    chat = FakeChat(retryable(429), completion("second"))
    result = make_client(chat, rec).complete(MESSAGES)

    assert result.text == "second"
    assert chat.complete_calls == 2
    assert rec.sleeps == [1.5]


def test_NFR_AVL_02_complete_gives_up_after_one_retry() -> None:
    chat = FakeChat(retryable(500), retryable(500), completion())
    with pytest.raises(LLMUnavailableError):
        make_client(chat).complete(MESSAGES)
    assert chat.complete_calls == 2


def test_NFR_AVL_02_complete_does_not_retry_other_errors() -> None:
    chat = FakeChat(LLMError("boom"), completion())
    with pytest.raises(LLMError):
        make_client(chat).complete(MESSAGES)
    assert chat.complete_calls == 1


async def test_NFR_AVL_02_acomplete_retry_once_on_5xx() -> None:
    rec = Recorder()
    chat = FakeChat(retryable(502), completion("again"))
    result = await make_client(chat, rec).acomplete(MESSAGES)
    assert result.text == "again"
    assert chat.complete_calls == 2
    assert rec.sleeps == [1.5]


async def test_NFR_AVL_02_acomplete_gives_up_after_one_retry() -> None:
    chat = FakeChat(retryable(500), retryable(500), completion())
    with pytest.raises(LLMUnavailableError):
        await make_client(chat).acomplete(MESSAGES)
    assert chat.complete_calls == 2


# -- timeouts (NFR-AVL-02) -------------------------------------------------------------------------


async def test_NFR_AVL_02_first_token_timeout() -> None:
    chat = FakeChat([0.4, *tokens("late")])
    client = make_client(chat, first_token_timeout_s=0.05, total_timeout_s=5.0)

    started = time.monotonic()
    with pytest.raises(LLMTimeoutError) as err:
        await collect(client)

    assert err.value.kind == "first_token"
    assert time.monotonic() - started < 0.35  # raised at the limit, not when the provider finished
    assert chat.closed.wait(2.0)  # upstream iterator is closed once the provider returns
    assert chat.stream_calls == 1  # timeouts are not retried


async def test_NFR_AVL_02_total_timeout_cancels_upstream() -> None:
    def endless() -> Iterator[Chunk]:
        while True:
            time.sleep(0.02)
            yield Chunk(text="t")

    chat = FakeChat(endless)
    client = make_client(chat, first_token_timeout_s=1.0, total_timeout_s=0.2)

    received = 0
    with pytest.raises(LLMTimeoutError) as err:
        async for _ in client.stream(MESSAGES, 10, 0.0):
            received += 1

    assert err.value.kind == "total"
    assert received > 0
    assert chat.closed.wait(2.0)


async def test_NFR_AVL_02_timeout_marks_span_as_error() -> None:
    tracer = FakeTracer()
    chat = FakeChat([0.3, *tokens("late")])
    with pytest.raises(LLMTimeoutError):
        await collect(make_client(chat, tracer=tracer, first_token_timeout_s=0.05))
    (span,) = tracer.spans
    assert span.attrs["status"] == "error"
    assert span.attrs["error"] == "LLMTimeoutError"
    assert span.ended


async def test_NFR_AVL_02_acomplete_total_timeout() -> None:
    def slow() -> Completion:
        time.sleep(0.4)
        return completion()

    client = make_client(FakeChat(slow), total_timeout_s=0.05)
    with pytest.raises(LLMTimeoutError) as err:
        await client.acomplete(MESSAGES)
    assert err.value.kind == "total"


async def test_NFR_AVL_02_event_loop_not_blocked_while_streaming() -> None:
    chat = FakeChat([0.3, *tokens("x")])
    client = make_client(chat)
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    await collect(client)
    task.cancel()
    assert ticks >= 10  # the loop kept running during the 0.3 s provider wait


# -- cancellation (Stop) ---------------------------------------------------------------------------


async def test_NFR_AVL_02_stopping_consumer_closes_provider_iterator() -> None:
    def endless() -> Iterator[Chunk]:
        while True:
            time.sleep(0.01)
            yield Chunk(text="t")

    chat = FakeChat(endless)
    tracer = FakeTracer()
    gen = make_client(chat, tracer=tracer).stream(MESSAGES, 10, 0.0)
    first = await anext(gen)
    assert first.text == "t"
    await gen.aclose()  # what the SSE layer does when the browser disconnects

    assert chat.closed.wait(2.0)
    (span,) = tracer.spans
    assert span.attrs["status"] == "cancelled"
    assert span.attrs["cancelled"] is True
    assert span.ended


async def test_NFR_AVL_02_task_cancellation_closes_provider_iterator() -> None:
    def endless() -> Iterator[Chunk]:
        while True:
            time.sleep(0.01)
            yield Chunk(text="t")

    chat = FakeChat(endless)
    client = make_client(chat)
    got_first = asyncio.Event()

    async def consume() -> None:
        async for _ in client.stream(MESSAGES, 10, 0.0):
            got_first.set()
            await asyncio.sleep(10)  # slow consumer, cancelled while waiting

    task = asyncio.create_task(consume())
    await asyncio.wait_for(got_first.wait(), 2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The abandoned async generator is finalised by the loop; wait without blocking the loop.
    assert await asyncio.to_thread(chat.closed.wait, 2.0)


async def test_NFR_AVL_02_task_cancelled_while_waiting_closes_provider_iterator() -> None:
    chat = FakeChat([0.3, *tokens("late")])
    client = make_client(chat)
    task = asyncio.create_task(collect(client))
    await asyncio.sleep(0.05)  # the client is now waiting for the first token
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(chat.closed.wait, 2.0)


async def test_NFR_AVL_02_stopping_after_final_chunk_is_not_cancelled() -> None:
    tracer = FakeTracer()
    gen = make_client(FakeChat(tokens("a")), tracer=tracer).stream(MESSAGES, 10, 0.0)
    async for chunk in gen:
        if chunk.done:
            break
    await gen.aclose()
    assert tracer.spans[0].attrs["status"] == "ok"


# -- embed / rerank routing (SRS §6.4, C-02) ----------------------------------------------------------


class FakeEmbedder:
    model_id = "bge-m3"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [[float(len(t)), 0.0] for t in texts]


class FakeReranker:
    model_id = "bge-reranker-v2-m3"

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(self, query: str, docs: list[str], top_n: int) -> list[tuple[int, float]]:
        self.calls.append((query, docs, top_n))
        return sorted(((i, float(len(d))) for i, d in enumerate(docs)), key=lambda p: -p[1])[:top_n]


def test_SRS_6_4_embed_routes_to_embedder_with_span() -> None:
    embedder, tracer = FakeEmbedder(), FakeTracer()
    client = LLMClient(FakeChat(), embedder=embedder, prices=PRICES, tracer=tracer)

    assert client.embed(["ab", "abc"]) == [[2.0, 0.0], [3.0, 0.0]]
    assert embedder.calls == [["ab", "abc"]]
    (span,) = tracer.spans
    assert span.name == "llm.embed" and span.ended
    assert span.attrs["model"] == "bge-m3"
    assert span.attrs["count"] == 2
    assert "cost_eur" not in span.attrs  # local embedder: no price lookup, no warning
    assert "latency_ms" in span.attrs


def test_SRS_6_4_rerank_routes_to_reranker_with_span() -> None:
    reranker, tracer = FakeReranker(), FakeTracer()
    client = LLMClient(FakeChat(), reranker=reranker, prices=PRICES, tracer=tracer)

    assert client.rerank("q", ["a", "abcd", "ab"], 2) == [(1, 4.0), (2, 2.0)]
    assert reranker.calls == [("q", ["a", "abcd", "ab"], 2)]
    (span,) = tracer.spans
    assert span.name == "llm.rerank" and span.ended
    assert span.attrs["model"] == "bge-reranker-v2-m3"
    assert span.attrs["count"] == 3


async def test_SRS_6_4_async_embed_and_rerank_run_in_thread() -> None:
    client = LLMClient(FakeChat(), embedder=FakeEmbedder(), reranker=FakeReranker(), prices=PRICES)
    assert await client.aembed(["x"]) == [[1.0, 0.0]]
    assert await client.arerank("q", ["a", "bb"], 1) == [(1, 2.0)]


def test_SRS_6_4_missing_providers_raise_clear_error() -> None:
    client = LLMClient(FakeChat(), prices=PRICES)
    with pytest.raises(ProviderNotConfiguredError, match="embedding"):
        client.embed(["x"])
    with pytest.raises(ProviderNotConfiguredError, match="reranker"):
        client.rerank("q", ["a"], 1)
    assert issubclass(ProviderNotConfiguredError, LLMError)


def test_SRS_6_4_provider_failure_is_recorded_on_span() -> None:
    class Broken:
        model_id = "bge-m3"

        def embed(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("gpu on fire")

    tracer = FakeTracer()
    client = LLMClient(FakeChat(), embedder=Broken(), prices=PRICES, tracer=tracer)
    with pytest.raises(RuntimeError):
        client.embed(["x"])
    assert tracer.spans[0].attrs["status"] == "error"
    assert tracer.spans[0].attrs["error"] == "RuntimeError"
    assert tracer.spans[0].ended


def test_FR_OBS_02_embed_and_rerank_do_not_warn_about_missing_price(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = LLMClient(FakeChat(), embedder=FakeEmbedder(), reranker=FakeReranker(), prices=PRICES)
    with caplog.at_level(logging.WARNING):
        client.embed(["a"])
        client.rerank("q", ["a"], 1)
    assert "no price" not in caplog.text


async def test_NFR_AVL_02_acomplete_cancel_marks_span_cancelled() -> None:
    def slow() -> Completion:
        time.sleep(0.3)
        return completion()

    tracer = FakeTracer()
    client = make_client(FakeChat(slow), tracer=tracer)
    task = asyncio.create_task(client.acomplete(MESSAGES))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    (span,) = tracer.spans
    assert span.attrs["status"] == "cancelled"
    assert span.attrs["cancelled"] is True
    assert span.ended


async def test_NFR_AVL_02_stream_wraps_raw_provider_errors() -> None:
    chat = FakeChat(RuntimeError("socket exploded"), tokens("x"))
    with pytest.raises(LLMUnavailableError) as err:
        await collect(make_client(chat))
    assert err.value.retryable is False
    assert chat.stream_calls == 1

    mid = FakeChat([Chunk(text="a"), ValueError("bad frame")])
    with pytest.raises(LLMUnavailableError):
        await collect(make_client(mid))


def test_NFR_AVL_02_complete_wraps_raw_provider_errors() -> None:
    with pytest.raises(LLMUnavailableError) as err:
        make_client(FakeChat(RuntimeError("boom"))).complete(MESSAGES)
    assert err.value.retryable is False


async def test_NFR_AVL_02_acomplete_wraps_raw_provider_errors() -> None:
    with pytest.raises(LLMUnavailableError) as err:
        await make_client(FakeChat(RuntimeError("boom"))).acomplete(MESSAGES)
    assert err.value.retryable is False


# -- defaults ----------------------------------------------------------------------------------------


def test_NFR_PORT_02_client_defaults_use_noop_tracer_and_default_prices() -> None:
    client = LLMClient(FakeChat(completion()))
    # default price table has no "fake-chat": cost 0, but the call works without tracer or prices
    result = client.complete(MESSAGES)
    assert result.cost_eur == Decimal(0)
