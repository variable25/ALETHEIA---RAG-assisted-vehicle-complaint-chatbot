"""``AnswerGenerator``: streams a grounded answer through the ``LLMClient`` (FR-GEN-01, FR-GEN-05).

Yields ``TextDelta`` pieces while the model writes, then one ``Finished`` with the full text, token usage
and cost. Closing the generator (the user pressed Stop) closes the ``LLMClient`` stream, which cancels
the upstream request.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from aletheia_model import Chunk, Message

from aletheia_api.generation.context import PromptSource, build_messages


class ChatStreamer(Protocol):
    """The streaming half of ``LLMClient`` (C-02: all model calls go through it)."""

    def stream(
        self, messages: list[Message], max_tokens: int, temperature: float
    ) -> AsyncGenerator[Chunk, None]: ...


@dataclass(frozen=True, slots=True)
class TextDelta:
    text: str


@dataclass(frozen=True, slots=True)
class Finished:
    text: str
    input_tokens: int
    output_tokens: int
    cost_eur: Decimal


class AnswerGenerator:
    def __init__(self, llm: ChatStreamer) -> None:
        self._llm = llm

    async def stream(
        self,
        system_prompt: str,
        question: str,
        language: str,
        sources: list[PromptSource],
        max_tokens: int,
        temperature: float,
    ) -> AsyncGenerator[TextDelta | Finished, None]:
        messages = build_messages(system_prompt, question, language, sources)
        parts: list[str] = []
        async with aclosing(self._llm.stream(messages, max_tokens, temperature)) as chunks:
            async for chunk in chunks:
                if chunk.text:
                    parts.append(chunk.text)
                    yield TextDelta(chunk.text)
                if chunk.done:
                    usage = chunk.usage
                    yield Finished(
                        text="".join(parts),
                        input_tokens=usage.input_tokens if usage else 0,
                        output_tokens=usage.output_tokens if usage else 0,
                        cost_eur=chunk.cost_eur or Decimal(0),
                    )
                    return
        yield Finished(text="".join(parts), input_tokens=0, output_tokens=0, cost_eur=Decimal(0))
