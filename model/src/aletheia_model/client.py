"""LLMClient: the only gateway to models (C-02).

Every embedding, rerank and chat call goes through here, so cost (FR-OBS-02), tracing, timeouts and
the single retry (NFR-AVL-02) live in one place and features never touch a provider.

Design notes
------------
* Providers are synchronous. ``stream`` runs the provider iterator in a dedicated daemon thread and
  hands chunks to the event loop through an ``asyncio.Queue``, so the loop is never blocked.
* Stop / cancel: when the consumer stops iterating (or its task is cancelled) a stop flag is set; the
  worker thread then closes the provider iterator, which closes the HTTP stream upstream. The close
  happens at the next chunk boundary or when the provider's own read timeout fires, whichever comes
  first (a generator cannot be closed from another thread while it is running).
* Cost of a streamed answer: the final chunk (``done=True``) carries ``usage`` and ``cost_eur``.
  ``complete`` returns a ``Completion`` with ``cost_eur`` filled. Both are also written to the span.
* Retry: one retry after a jittered 1-3 s sleep on a retryable error (HTTP 429 / 5xx), and for
  streams only when no token has been emitted yet. Timeouts are never retried.
* Time limits: first token within ``first_token_timeout_s``, whole call within ``total_timeout_s``
  (the retry sleep counts). The sync ``complete`` cannot interrupt a blocking provider call, so it
  relies on the provider's own timeout per attempt and only checks the total budget between attempts;
  ``acomplete`` enforces the total budget strictly.
* Errors: any non-``LLMError`` exception raised by a provider is wrapped into a non-retryable
  ``LLMUnavailableError`` (stream, complete, acomplete), so callers never see raw library errors.

Consumer rules
--------------
* Consumers of ``stream()`` must iterate it inside ``contextlib.aclosing(...)`` (or call ``aclose()``
  themselves). An async generator that is simply abandoned is only finalised later by the event loop,
  so the upstream request would not be cancelled promptly when the browser presses Stop.
* Known limitation (follow-up): after a timeout or Stop, the upstream request is cancelled at the next
  chunk boundary or when the provider's own read timeout fires, not instantly.
"""

from __future__ import annotations

import asyncio
import random
import threading
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Iterator
from contextlib import aclosing, contextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import cast

from pydantic import BaseModel

from aletheia_model.errors import (
    LLMError,
    LLMTimeoutError,
    LLMUnavailableError,
    ProviderNotConfiguredError,
)
from aletheia_model.interfaces import (
    ChatProvider,
    EmbeddingProvider,
    NoopTracer,
    Reranker,
    Span,
    Tracer,
)
from aletheia_model.pricing import PriceTable, default_price_table
from aletheia_model.types import Chunk, Completion, Message, Scored, Usage

_RETRY_DELAY_RANGE_S = (1.0, 3.0)
_NO_USAGE = Usage(input_tokens=0, output_tokens=0)


def _unexpected(exc: Exception) -> LLMUnavailableError:
    """Wrap a raw provider/library exception so the API never sees it (non-retryable)."""
    return LLMUnavailableError(f"provider failed: {type(exc).__name__}: {exc}")


@dataclass(frozen=True, slots=True)
class _Event:
    """A message from the provider thread: a chunk, an error, or (both empty) end of stream."""

    chunk: Chunk | None = None
    error: BaseException | None = None


class LLMClient:
    """The only gateway to models. See the module docstring for the retry, timeout and Stop rules."""

    def __init__(
        self,
        chat: ChatProvider,
        embedder: EmbeddingProvider | None = None,
        reranker: Reranker | None = None,
        prices: PriceTable | None = None,
        tracer: Tracer | None = None,
        first_token_timeout_s: float = 10.0,
        total_timeout_s: float = 30.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
        sync_sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._chat = chat
        self._embedder = embedder
        self._reranker = reranker
        self._prices = prices if prices is not None else default_price_table()
        self._tracer: Tracer = tracer if tracer is not None else NoopTracer()
        self._first_token_timeout_s = first_token_timeout_s
        self._total_timeout_s = total_timeout_s
        self._sleep = sleep
        self._jitter = jitter
        self._sync_sleep = sync_sleep

    # -- cost -----------------------------------------------------------------------------------

    def cost(self, usage: Usage, model_id: str | None = None) -> Decimal:
        """Cost in EUR of ``usage`` (FR-OBS-02); ``model_id`` defaults to the chat model."""
        return self._prices.cost(model_id or self._chat.model_id, usage)

    # -- embeddings and reranking (sync; the *a* variants run them in a worker thread) ----------

    def embed(self, texts: list[str]) -> list[list[float]]:
        embedder = self._embedder
        if embedder is None:
            raise ProviderNotConfiguredError("no embedding provider is configured")
        with self._timed_span("llm.embed", embedder.model_id) as span:
            span.set_attribute("count", len(texts))
            return embedder.embed(texts)

    def rerank(self, query: str, docs: list[str], n: int) -> list[Scored]:
        reranker = self._reranker
        if reranker is None:
            raise ProviderNotConfiguredError("no reranker is configured")
        with self._timed_span("llm.rerank", reranker.model_id) as span:
            span.set_attribute("count", len(docs))
            return reranker.rerank(query, docs, n)

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed, texts)

    async def arerank(self, query: str, docs: list[str], n: int) -> list[Scored]:
        return await asyncio.to_thread(self.rerank, query, docs, n)

    # -- chat: complete -------------------------------------------------------------------------

    def complete(self, messages: list[Message], schema: type[BaseModel] | None = None) -> Completion:
        deadline = time.monotonic() + self._total_timeout_s
        attempt = 0
        with self._timed_span("llm.complete", self._chat.model_id) as span:
            while True:
                attempt += 1
                try:
                    completion = self._chat.complete(messages, schema)
                    break
                except LLMError as exc:
                    delay = self._retry_delay(exc, attempt, deadline)
                    if delay is None:
                        raise
                    self._sync_sleep(delay)
                except Exception as exc:
                    raise _unexpected(exc) from exc
            span.set_attribute("attempts", attempt)
            return self._priced(completion, span)

    async def acomplete(self, messages: list[Message], schema: type[BaseModel] | None = None) -> Completion:
        deadline = time.monotonic() + self._total_timeout_s
        attempt = 0
        with self._timed_span("llm.complete", self._chat.model_id) as span:
            while True:
                attempt += 1
                remaining = deadline - time.monotonic()
                try:
                    completion = await asyncio.wait_for(
                        asyncio.to_thread(self._chat.complete, messages, schema), timeout=max(remaining, 0.0)
                    )
                    break
                except TimeoutError:
                    raise LLMTimeoutError(
                        f"LLM call exceeded {self._total_timeout_s}s", kind="total"
                    ) from None
                except LLMError as exc:
                    delay = self._retry_delay(exc, attempt, deadline)
                    if delay is None:
                        raise
                    await self._sleep(delay)
                except Exception as exc:
                    raise _unexpected(exc) from exc
            span.set_attribute("attempts", attempt)
            return self._priced(completion, span)

    # -- chat: stream ---------------------------------------------------------------------------

    async def stream(
        self, messages: list[Message], max_tokens: int, temperature: float
    ) -> AsyncGenerator[Chunk, None]:
        """Stream a chat answer. The last chunk has ``done=True``, ``usage`` and ``cost_eur``."""
        model_id = self._chat.model_id
        started = time.monotonic()
        deadline = started + self._total_timeout_s
        attempt = 0
        emitted = False
        completed = False
        status = "ok"
        with self._tracer.span("llm.stream") as span:
            span.set_attribute("model", model_id)
            try:
                while True:
                    attempt += 1
                    try:
                        source = self._provider_chunks(messages, max_tokens, temperature, deadline)
                        async with aclosing(source):
                            async for chunk in source:
                                if chunk.done:
                                    final = self._final_chunk(chunk, model_id, span)
                                    completed = True
                                    yield final
                                    return
                                emitted = emitted or bool(chunk.text)
                                yield chunk
                        # The provider ended without a final chunk: report an empty usage.
                        final = self._final_chunk(Chunk(text="", done=True), model_id, span)
                        completed = True
                        yield final
                        return
                    except LLMError as exc:
                        delay = None if emitted else self._retry_delay(exc, attempt, deadline)
                        if delay is None:
                            raise
                        await self._sleep(delay)
            except (GeneratorExit, asyncio.CancelledError):
                if not completed:
                    status = "cancelled"
                    span.set_attribute("cancelled", True)
                raise
            except Exception as exc:
                status = "error"
                span.set_attribute("error", type(exc).__name__)
                raise
            finally:
                span.set_attribute("status", status)
                span.set_attribute("attempts", attempt)
                span.set_attribute("latency_ms", round((time.monotonic() - started) * 1000, 1))

    async def _provider_chunks(
        self, messages: list[Message], max_tokens: int, temperature: float, deadline: float
    ) -> AsyncGenerator[Chunk, None]:
        """One attempt: run the provider iterator in a thread and enforce the time limits."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[_Event] = asyncio.Queue()
        stop = threading.Event()
        worker = threading.Thread(
            target=self._run_provider,
            args=(messages, max_tokens, temperature, loop, queue, stop),
            name="llm-stream",
            daemon=True,
        )
        worker.start()
        awaiting_first_token = True
        try:
            while True:
                remaining = deadline - time.monotonic()
                first_token_limit = awaiting_first_token and self._first_token_timeout_s < remaining
                limit = self._first_token_timeout_s if first_token_limit else remaining
                try:
                    if limit <= 0:
                        raise TimeoutError
                    event = await asyncio.wait_for(queue.get(), timeout=limit)
                except TimeoutError:
                    if first_token_limit:
                        raise LLMTimeoutError(
                            f"no first token within {self._first_token_timeout_s}s", kind="first_token"
                        ) from None
                    raise LLMTimeoutError(
                        f"answer not finished within {self._total_timeout_s}s", kind="total"
                    ) from None
                if event.error is not None:
                    raise event.error
                chunk = event.chunk
                if chunk is None:
                    return
                if chunk.text or chunk.done:
                    awaiting_first_token = False
                yield chunk
                if chunk.done:
                    return
        finally:
            stop.set()

    def _run_provider(
        self,
        messages: list[Message],
        max_tokens: int,
        temperature: float,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[_Event],
        stop: threading.Event,
    ) -> None:
        """Worker thread body: pull from the provider and forward to the loop until told to stop."""

        def put(event: _Event) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:  # the event loop is closed, nobody is listening any more
                stop.set()

        iterator: Iterator[Chunk] | None = None
        try:
            if stop.is_set():
                return
            iterator = iter(self._chat.stream(messages, max_tokens, temperature))
            for chunk in iterator:
                if stop.is_set():
                    return
                put(_Event(chunk=chunk))
            put(_Event())
        except LLMError as exc:
            put(_Event(error=exc))
        except Exception as exc:
            put(_Event(error=_unexpected(exc)))
        finally:
            close = cast("Callable[[], object] | None", getattr(iterator, "close", None))
            if close is not None:
                close()

    def _final_chunk(self, chunk: Chunk, model_id: str, span: Span) -> Chunk:
        usage = chunk.usage if chunk.usage is not None else _NO_USAGE
        cost = self.cost(usage, model_id)
        span.set_attribute("input_tokens", usage.input_tokens)
        span.set_attribute("output_tokens", usage.output_tokens)
        span.set_attribute("cost_eur", cost)
        return chunk.model_copy(update={"usage": usage, "cost_eur": cost})

    # -- shared helpers -------------------------------------------------------------------------

    def _priced(self, completion: Completion, span: Span) -> Completion:
        cost = self.cost(completion.usage, completion.model_id)
        span.set_attribute("input_tokens", completion.usage.input_tokens)
        span.set_attribute("output_tokens", completion.usage.output_tokens)
        span.set_attribute("cost_eur", cost)
        return completion.model_copy(update={"cost_eur": cost})

    def _retry_delay(self, exc: LLMError, attempt: int, deadline: float) -> float | None:
        """Seconds to wait before the one allowed retry, or None when the error must be raised."""
        if attempt > 1 or not isinstance(exc, LLMUnavailableError) or not exc.retryable:
            return None
        delay = self._jitter(*_RETRY_DELAY_RANGE_S)
        if deadline - time.monotonic() <= delay:
            return None  # no time budget left for a retry
        return delay

    @contextmanager
    def _timed_span(self, name: str, model_id: str) -> Generator[Span]:
        """A span with ``model``, ``latency_ms``, ``status`` and (on failure) ``error`` filled in."""
        started = time.monotonic()
        with self._tracer.span(name) as span:
            span.set_attribute("model", model_id)
            status = "ok"
            try:
                yield span
            except BaseException as exc:
                if isinstance(exc, asyncio.CancelledError):
                    status = "cancelled"
                    span.set_attribute("cancelled", True)
                else:
                    status = "error"
                    span.set_attribute("error", type(exc).__name__)
                raise
            finally:
                span.set_attribute("status", status)
                span.set_attribute("latency_ms", round((time.monotonic() - started) * 1000, 1))
