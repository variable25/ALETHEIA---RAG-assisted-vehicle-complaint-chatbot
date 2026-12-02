"""English translation of a question for the full-text search (FR-LANG-03).

The full-text index is English, so a German question is translated before the keyword search. The
vector search keeps the original question (BGE-M3 is multilingual). Translation is a model call through
``LLMClient`` (C-02) with the versioned prompt ``translate``; it is the only extra call of a German
question and its tokens and cost are counted with the answer.

Translation must never break a question: if the call fails or returns something unusable, ``translate``
returns ``None`` and the search uses the original text (the vector half still works).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from aletheia_model import LLMError, Message
from aletheia_model.types import Completion

from aletheia_api.generation.prompts import PromptNotFoundError, PromptStore

logger = logging.getLogger(__name__)

MAX_GROWTH = 4  # a translation more than 4 times longer than the question is not a translation
_QUOTES = "\"'" + chr(0x201C) + chr(0x201D)


class Completer(Protocol):
    """The non-streaming half of ``LLMClient``."""

    async def acomplete(self, messages: list[Message], schema: None = None) -> Completion: ...


@dataclass(frozen=True, slots=True)
class Translation:
    text: str
    input_tokens: int
    output_tokens: int
    cost_eur: Decimal


class QuestionTranslator:
    def __init__(self, llm: Completer, prompts: PromptStore) -> None:
        self._llm = llm
        self._prompts = prompts

    async def translate(self, question: str, version: str) -> Translation | None:
        """The English text of ``question``, or ``None`` when the translation did not work."""
        try:
            system = self._prompts.get("translate", version)
            completion = await self._llm.acomplete(
                [Message(role="system", content=system), Message(role="user", content=question.strip())]
            )
        except (LLMError, PromptNotFoundError) as exc:
            logger.warning("translation_failed", extra={"error": type(exc).__name__})
            return None
        text = _clean(completion.text)
        if not text or len(text) > MAX_GROWTH * max(len(question), 20):
            logger.warning("translation_unusable", extra={"length": len(text)})
            return None
        return Translation(
            text,
            completion.usage.input_tokens,
            completion.usage.output_tokens,
            completion.cost_eur or Decimal(0),
        )


def _clean(raw: str) -> str:
    """First non-empty line, without quotes or a leading label such as ``Translation:``."""
    for line in raw.strip().splitlines():
        line = line.strip().strip(_QUOTES)
        if line.lower().startswith("translation:"):
            line = line.split(":", 1)[1].strip().strip(_QUOTES)
        if line:
            return line
    return ""
