"""Follow-up question rewriting (FR-RET-05, UC-06).

"And for 2022?" finds nothing on its own, so for every question after the first in a conversation the
last turns are shown to the model, which writes one standalone question. Retrieval and answering use that
question; the original stays the user's message and the rewritten one is shown on hover.

A model call through ``LLMClient`` with the versioned prompt ``rewrite``. It must never break a question:
on any failure or an unusable result ``rewrite`` returns ``None`` and the original question is used.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from aletheia_model import LLMError, Message
from aletheia_model.types import Completion

from aletheia_api.generation.prompts import PromptNotFoundError, PromptStore
from aletheia_api.generation.topic import introduces_new_terms
from aletheia_api.repositories.conversation_repo import Turn
from aletheia_api.retrieval.vehicle import VehicleCatalog

logger = logging.getLogger(__name__)

MAX_ANSWER_CHARS = 400  # an earlier answer is shown to the model only in part
MAX_GROWTH = 6
OFF_TOPIC = "OFF_TOPIC"  # what a prompt that judges topics (rewrite v3+) answers for an unrelated message
_QUOTES = "\"'" + chr(0x201C) + chr(0x201D)


class Completer(Protocol):
    async def acomplete(self, messages: list[Message], schema: None = None) -> Completion: ...


@dataclass(frozen=True, slots=True)
class Rewrite:
    text: str
    input_tokens: int
    output_tokens: int
    cost_eur: Decimal
    off_topic: bool = False  # the model said the message has nothing to do with vehicles (text is then "")


def render_history(turns: list[Turn]) -> str:
    lines: list[str] = []
    for turn in turns:
        answer = " ".join(turn.answer.split())
        if len(answer) > MAX_ANSWER_CHARS:
            answer = answer[: MAX_ANSWER_CHARS - 1].rstrip() + "…"
        lines.append(f"User: {' '.join(turn.question.split())}\nAssistant: {answer}")
    return "\n".join(lines)


def judges_topic(prompt: str) -> bool:
    """True when a rewrite prompt can answer ``OFF_TOPIC`` (rewrite v3 and later)."""
    return OFF_TOPIC in prompt


class FollowUpRewriter:
    def __init__(
        self, llm: Completer, prompts: PromptStore, vehicles: Callable[[], VehicleCatalog] | None = None
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._vehicles = vehicles

    async def rewrite(self, turns: list[Turn], question: str, version: str) -> Rewrite | None:
        """A standalone version of ``question``, or ``None`` (no history, or the rewrite did not work)."""
        if not turns:
            return None
        try:
            system = self._prompts.get("rewrite", version)
            user = (
                f"<history>\n{render_history(turns)}\n</history>\n\n"
                f"Follow-up question: {' '.join(question.split())}"
            )
            completion = await self._llm.acomplete(
                [Message(role="system", content=system), Message(role="user", content=user)]
            )
        except (LLMError, PromptNotFoundError) as exc:
            logger.warning("rewrite_failed", extra={"error": type(exc).__name__})
            return None
        text = _clean(completion.text)
        cost = completion.cost_eur or Decimal(0)
        if text.strip(" .").upper() == OFF_TOPIC:
            usage = completion.usage
            return Rewrite("", usage.input_tokens, usage.output_tokens, cost, off_topic=True)
        if not text or len(text) > MAX_GROWTH * max(len(question), 60):
            logger.warning("rewrite_unusable", extra={"length": len(text)})
            return None
        history = render_history(turns)
        try:
            invented = introduces_new_terms(text, question, history, self._vehicles)
        except Exception:  # the guard needs the vehicle catalog; without it the other checks still run
            invented = introduces_new_terms(text, question, history)
        if invented:
            # The rewrite added a year, make or component that nobody mentioned: use the message as typed.
            logger.warning("rewrite_added_terms")
            return None
        return Rewrite(
            text,
            completion.usage.input_tokens,
            completion.usage.output_tokens,
            cost,
        )


def _clean(raw: str) -> str:
    for line in raw.strip().splitlines():
        line = line.strip().strip(_QUOTES)
        lowered = line.lower()
        for label in ("standalone question:", "rewritten question:", "question:"):
            if lowered.startswith(label):
                line = line[len(label) :].strip().strip(_QUOTES)
                break
        if line:
            return line
    return ""
