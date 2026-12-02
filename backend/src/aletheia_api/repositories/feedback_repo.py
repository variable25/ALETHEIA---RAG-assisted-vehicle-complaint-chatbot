"""Feedback on answers (FR-FB-01..03, FR-ADM-05; table ``feedback``). Use with ``asyncio.to_thread``."""

from __future__ import annotations

import datetime
import uuid
from dataclasses import dataclass
from typing import Any

from psycopg import sql

from aletheia_api.repositories.chunk_repo import ConnectionFactory, translate_db_errors

MAX_LISTED = 200

_CONTEXT = sql.SQL(
    """SELECT m.id, m.conversation_id, m.trace_id, m.config_id,
              (SELECT u.text FROM messages u
               WHERE u.conversation_id = m.conversation_id AND u.role = 'user'
                 AND u.created_at <= m.created_at
               ORDER BY u.created_at DESC LIMIT 1)
       FROM messages m JOIN conversations c ON c.id = m.conversation_id
       WHERE m.id = %(message_id)s AND c.session_id = %(session_id)s AND m.role = 'assistant'"""
)
_UPSERT = sql.SQL(
    """INSERT INTO feedback (message_id, rating, reasons, comment, config_id, trace_id, question_text)
       VALUES (%(message_id)s, %(rating)s::rating_value, %(reasons)s, %(comment)s, %(config_id)s,
               %(trace_id)s, %(question)s)
       ON CONFLICT (message_id) DO UPDATE SET rating = EXCLUDED.rating, reasons = EXCLUDED.reasons,
           comment = EXCLUDED.comment, updated_at = now()
       RETURNING id"""
)
_LIST = sql.SQL(
    """SELECT f.id, f.message_id, m.conversation_id, f.rating::text, f.reasons, f.comment, f.config_id,
              f.trace_id, f.question_text, f.created_at, f.updated_at
       FROM feedback f LEFT JOIN messages m ON m.id = f.message_id
       WHERE (%(rating)s::text IS NULL OR f.rating::text = %(rating)s::text)
         AND (%(reason)s::text IS NULL OR %(reason)s::text = ANY(f.reasons))
         AND (%(config_id)s::uuid IS NULL OR f.config_id = %(config_id)s::uuid)
         AND (%(since)s::date IS NULL OR f.created_at >= %(since)s::date)
       ORDER BY f.created_at DESC, f.id LIMIT %(limit)s"""
)


@dataclass(frozen=True, slots=True)
class MessageContext:
    """What a rating needs to know about the answer it rates."""

    message_id: uuid.UUID
    conversation_id: uuid.UUID
    trace_id: str | None
    config_id: uuid.UUID | None
    question: str | None


@dataclass(frozen=True, slots=True)
class FeedbackRow:
    id: uuid.UUID
    message_id: uuid.UUID | None
    conversation_id: uuid.UUID | None
    rating: str
    reasons: list[str]
    comment: str | None
    config_id: uuid.UUID | None
    trace_id: str | None
    question_text: str | None
    created_at: datetime.datetime
    updated_at: datetime.datetime


class FeedbackRepository:
    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    def message_context(self, message_id: uuid.UUID, session_id: str) -> MessageContext | None:
        """The answer, only if it belongs to a conversation of this session."""
        with translate_db_errors("feedback_context"), self._connect() as conn:
            row = conn.execute(_CONTEXT, {"message_id": message_id, "session_id": session_id}).fetchone()
        return MessageContext(*row) if row else None

    def upsert(
        self, context: MessageContext, rating: str, reasons: list[str], comment: str | None
    ) -> uuid.UUID:
        """One rating per answer: a second one replaces the first (FR-FB-01)."""
        with translate_db_errors("feedback_upsert"), self._connect() as conn:
            row = conn.execute(
                _UPSERT,
                {
                    "message_id": context.message_id,
                    "rating": rating,
                    "reasons": reasons,
                    "comment": comment,
                    "config_id": context.config_id,
                    "trace_id": context.trace_id,
                    "question": context.question,
                },
            ).fetchone()
        assert row is not None
        return row[0]

    def list(
        self,
        rating: str | None = None,
        reason: str | None = None,
        config_id: uuid.UUID | None = None,
        since: datetime.date | None = None,
    ) -> list[FeedbackRow]:
        params: dict[str, Any] = {
            "rating": rating,
            "reason": reason,
            "config_id": config_id,
            "since": since,
            "limit": MAX_LISTED,
        }
        with translate_db_errors("feedback_list"), self._connect() as conn:
            rows = conn.execute(_LIST, params).fetchall()
        return [
            FeedbackRow(
                id=r[0],
                message_id=r[1],
                conversation_id=r[2],
                rating=r[3],
                reasons=list(r[4] or []),
                comment=r[5],
                config_id=r[6],
                trace_id=r[7],
                question_text=r[8],
                created_at=r[9],
                updated_at=r[10],
            )
            for r in rows
        ]
