"""Errors raised by the AI layer.

The API maps them to its error codes: ``LLMTimeoutError`` -> ``llm_timeout``,
``LLMUnavailableError`` -> ``llm_unavailable``. Messages are for logs, never shown to users.
"""

from __future__ import annotations

from typing import Literal

TimeoutKind = Literal["first_token", "total", "provider"]


class LLMError(Exception):
    """Base class for every error the AI layer raises on purpose."""


class LLMTimeoutError(LLMError):
    """A model call took too long (NFR-AVL-02). Never retried.

    ``kind`` says which limit was hit: ``first_token`` (10 s), ``total`` (30 s) or ``provider``
    (the provider's own network timeout).
    """

    def __init__(self, message: str = "LLM call timed out", *, kind: TimeoutKind = "provider") -> None:
        super().__init__(message)
        self.kind: TimeoutKind = kind


class LLMUnavailableError(LLMError):
    """The provider could not serve the call.

    ``retryable`` is true for HTTP 429 and 5xx (one retry, NFR-AVL-02); ``status_code`` is the HTTP
    status when there was one.
    """

    def __init__(
        self,
        message: str = "LLM provider unavailable",
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class LLMInvalidOutputError(LLMError):
    """The provider answered, but the structured output did not match the requested schema."""


class ProviderNotConfiguredError(LLMError):
    """The LLMClient was asked for a capability it has no provider for (e.g. rerank without a reranker)."""
