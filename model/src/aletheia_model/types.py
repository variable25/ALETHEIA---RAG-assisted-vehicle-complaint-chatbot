"""Value types shared by every provider and by the LLMClient (SRS §6.4)."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant"]

# (index into the input list, relevance score) as returned by a Reranker.
Scored = tuple[int, float]


class _Value(BaseModel):
    """Immutable value object."""

    model_config = ConfigDict(frozen=True)


class Message(_Value):
    """One chat message."""

    role: Role
    content: str


class Usage(_Value):
    """Token usage of one model call (input = prompt tokens, output = generated tokens)."""

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class Chunk(_Value):
    """One streamed piece of a chat answer.

    Providers emit text chunks and finish with one chunk where ``done`` is true and ``usage`` is set.
    ``LLMClient.stream`` additionally fills ``cost_eur`` on that final chunk (FR-OBS-02), so callers
    never need provider-specific code to learn the cost of a streamed answer.
    """

    text: str
    usage: Usage | None = None
    done: bool = False
    cost_eur: Decimal | None = None


class Completion(_Value):
    """A complete (non-streamed) chat answer.

    ``parsed`` holds the validated structured output when a schema was requested.
    ``cost_eur`` is filled by ``LLMClient`` (FR-OBS-02), providers leave it empty.
    """

    text: str
    usage: Usage
    model_id: str
    parsed: BaseModel | None = None
    cost_eur: Decimal | None = None
