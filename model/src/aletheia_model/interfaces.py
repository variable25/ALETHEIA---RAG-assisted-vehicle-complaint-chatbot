"""Provider interfaces (SRS §6.4, class diagram 2). Adapters implement these, features never see them.

All provider methods are synchronous; ``LLMClient`` bridges them to async code.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import TracebackType
from typing import Protocol

from pydantic import BaseModel

from aletheia_model.types import Chunk, Completion, Message, Scored


class EmbeddingProvider(Protocol):
    model_id: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    model_id: str

    def rerank(self, query: str, docs: list[str], top_n: int) -> list[Scored]: ...


class ChatProvider(Protocol):
    model_id: str

    def stream(self, messages: list[Message], max_tokens: int, temperature: float) -> Iterator[Chunk]:
        """Yield text chunks, then one final chunk with ``done=True`` and ``usage`` set.

        Closing the returned iterator must cancel the upstream request.
        """
        ...

    def complete(self, messages: list[Message], schema: type[BaseModel] | None = None) -> Completion: ...


class Span(Protocol):
    """One timed step of a trace. Used as a context manager; it ends when the block exits.

    ``LLMClient`` sets ``model``, ``input_tokens``, ``output_tokens``, ``cost_eur`` (a ``Decimal``),
    ``latency_ms`` and ``status`` (plus ``error`` when a call failed). Tracer adapters convert values
    to whatever their backend needs.
    """

    def set_attribute(self, key: str, value: object) -> None: ...

    def __enter__(self) -> Span: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None: ...


class Tracer(Protocol):
    def span(self, name: str) -> Span: ...

    def score(self, trace_id: str, name: str, value: float) -> None: ...


class NoopSpan:
    """A span that records nothing."""

    def set_attribute(self, key: str, value: object) -> None:
        return None

    def __enter__(self) -> NoopSpan:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        return None


class NoopTracer:
    """Default tracer: tracing off."""

    def span(self, name: str) -> NoopSpan:
        return NoopSpan()

    def score(self, trace_id: str, name: str, value: float) -> None:
        return None
