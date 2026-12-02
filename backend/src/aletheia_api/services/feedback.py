"""Feedback on answers (FR-FB-01..03) and the admin views of feedback and costs (FR-ADM-05, FR-OBS-02).

A rating is saved with the conversation, message, trace and config of the answer it rates, and also attached
to the trace as a score ``user_feedback`` (1 for thumbs up, 0 for thumbs down) so the two link to each other.
A rating of someone else's answer looks like an answer that does not exist. A tracer problem never loses a
rating: the row is saved first and the score is best effort.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import uuid
from decimal import Decimal
from typing import Literal, Protocol

from pydantic import BaseModel

from aletheia_api.repositories.feedback_repo import FeedbackRow, MessageContext

logger = logging.getLogger(__name__)

Reason = Literal[
    "wrong_facts", "missing_information", "wrong_citation", "not_relevant", "wrong_language", "other"
]
SCORE_NAME = "user_feedback"


class FeedbackData(Protocol):
    def message_context(self, message_id: uuid.UUID, session_id: str) -> MessageContext | None: ...

    def upsert(
        self, context: MessageContext, rating: str, reasons: list[str], comment: str | None
    ) -> uuid.UUID: ...

    def list(
        self,
        rating: str | None = ...,
        reason: str | None = ...,
        config_id: uuid.UUID | None = ...,
        since: datetime.date | None = ...,
    ) -> list[FeedbackRow]: ...


class CostData(Protocol):
    def recent(self, days: int) -> list[tuple[datetime.date, Decimal, int]]: ...


class ScoreSink(Protocol):
    def score(self, trace_id: str, name: str, value: float) -> None: ...


class CostSummary(BaseModel):
    day: datetime.date
    cost_eur: float
    calls: int


class Costs(BaseModel):
    today: CostSummary
    cap_eur: float
    remaining_eur: float
    cap_reached: bool
    days: list[CostSummary]


class FeedbackService:
    def __init__(
        self,
        feedback: FeedbackData,
        costs: CostData,
        tracer: ScoreSink,
        cap_eur: Decimal,
        clock: type[datetime.datetime] = datetime.datetime,
    ) -> None:
        self._feedback = feedback
        self._costs = costs
        self._tracer = tracer
        self._cap = cap_eur
        self._clock = clock

    async def submit(
        self,
        message_id: uuid.UUID,
        session_id: str,
        rating: Literal["up", "down"],
        reasons: list[str],
        comment: str | None,
    ) -> bool:
        """Save the rating. ``False`` when the answer is not one of this session's."""
        context = await asyncio.to_thread(self._feedback.message_context, message_id, session_id)
        if context is None:
            return False
        # Reasons only make sense for a thumbs-down; the form is optional and the rating counts anyway.
        kept = list(dict.fromkeys(reasons)) if rating == "down" else []
        await asyncio.to_thread(self._feedback.upsert, context, rating, kept, (comment or "").strip() or None)
        if context.trace_id:
            try:
                await asyncio.to_thread(
                    self._tracer.score, context.trace_id, SCORE_NAME, 1.0 if rating == "up" else 0.0
                )
            except Exception as exc:
                logger.warning("feedback_score_failed", extra={"error": type(exc).__name__})
        return True

    async def list(
        self,
        rating: str | None,
        reason: str | None,
        config_id: uuid.UUID | None,
        since: datetime.date | None,
    ) -> list[FeedbackRow]:
        return await asyncio.to_thread(self._feedback.list, rating, reason, config_id, since)

    async def costs(self, days: int = 30) -> Costs:
        """Daily totals, today's spend against the cap (FR-OBS-02, NFR-SEC-08)."""
        rows = await asyncio.to_thread(self._costs.recent, days)
        today = self._clock.now(datetime.UTC).date()
        summaries = [CostSummary(day=d, cost_eur=float(c), calls=n) for d, c, n in rows]
        spent = next((s for s in summaries if s.day == today), CostSummary(day=today, cost_eur=0.0, calls=0))
        cap = float(self._cap)
        return Costs(
            today=spent,
            cap_eur=cap,
            remaining_eur=max(cap - spent.cost_eur, 0.0),
            cap_reached=cap <= 0 or spent.cost_eur >= cap,
            days=summaries,
        )
