"""Conversations and messages (FR-RET-05, FR-UI-07; table ``conversations`` and ``messages``).

Only what the chat stream needs: check that a conversation belongs to the session, store a user
question and an assistant answer, and read the last turns for the follow-up rewrite. Listing, renaming and
deleting conversations belong to BE-12. Synchronous: call with ``asyncio.to_thread``.

The API role may insert, update and delete in these tables (NFR-SEC-03). Every query is parameterised.
Conversations are looked up **with the session ID**, so one session can never read another one's turns.
"""

from __future__ import annotations

import datetime
import uuid
from dataclasses import dataclass, field
from typing import Any

from psycopg import sql
from psycopg.types.json import Jsonb

from aletheia_api.repositories.chunk_repo import ConnectionFactory, translate_db_errors

TITLE_CHARS = 60  # the conversation title is the first question, cut here (FR-UI-07)

_OWNS = sql.SQL("SELECT 1 FROM conversations WHERE id = %(id)s AND session_id = %(session_id)s")
_CREATE = sql.SQL(
    """INSERT INTO conversations (id, session_id, title) VALUES (%(id)s, %(session_id)s, %(title)s)
       ON CONFLICT (id) DO NOTHING"""
)
_ADD = sql.SQL(
    """INSERT INTO messages (id, conversation_id, role, text, language, rewritten_question, filters,
           citations, answer_type, flags, trace_id)
       VALUES (%(id)s, %(conversation_id)s, %(role)s::message_role, %(text)s, %(language)s,
           %(rewritten_question)s, %(filters)s, %(citations)s, %(answer_type)s::answer_type, %(flags)s,
           %(trace_id)s)"""
)
_TOUCH = sql.SQL("UPDATE conversations SET updated_at = now() WHERE id = %(id)s")
_RECENT = sql.SQL(
    """SELECT role::text, text, answer_type::text, language, rewritten_question
       FROM messages WHERE conversation_id = %(id)s ORDER BY created_at DESC, id LIMIT %(limit)s"""
)


_LIST = sql.SQL(
    """SELECT id, title, updated_at FROM conversations WHERE session_id = %(session_id)s
       ORDER BY updated_at DESC, id LIMIT %(limit)s"""
)
_GET = sql.SQL(
    "SELECT id, title, updated_at FROM conversations WHERE id = %(id)s AND session_id = %(session_id)s"
)
_MESSAGES = sql.SQL(
    """SELECT m.id, m.role::text, m.text, m.answer_type::text, m.language, m.rewritten_question, m.filters,
              m.citations, m.flags, m.trace_id, m.created_at, f.rating::text
       FROM messages m LEFT JOIN feedback f ON f.message_id = m.id
       WHERE m.conversation_id = %(id)s ORDER BY m.created_at, m.role"""
)
_RENAME = sql.SQL(
    "UPDATE conversations SET title = %(title)s WHERE id = %(id)s AND session_id = %(session_id)s"
)
_DELETE = sql.SQL("DELETE FROM conversations WHERE id = %(id)s AND session_id = %(session_id)s")

MAX_LISTED = 30  # FR-UI-07: the last 30 conversations of a session


@dataclass(frozen=True, slots=True)
class ConversationRow:
    id: uuid.UUID
    title: str
    updated_at: datetime.datetime


@dataclass(frozen=True, slots=True)
class MessageRow:
    id: uuid.UUID
    role: str
    text: str
    answer_type: str | None
    language: str | None
    rewritten_question: str | None
    filters: dict[str, Any]
    citations: list[dict[str, Any]]
    flags: list[str]
    trace_id: str | None
    created_at: datetime.datetime
    rating: str | None


@dataclass(frozen=True, slots=True)
class ConversationDetail:
    conversation: ConversationRow
    messages: list[MessageRow]


@dataclass(frozen=True, slots=True)
class Turn:
    """One finished exchange: the user's question and the assistant's reply."""

    question: str
    answer: str
    language: str | None = None
    rewritten: str | None = None  # the standalone question the follow-up was searched as, if any


@dataclass(frozen=True, slots=True)
class StoredMessage:
    id: uuid.UUID
    conversation_id: uuid.UUID
    role: str  # "user" | "assistant"
    text: str
    language: str | None = None
    rewritten_question: str | None = None
    filters: dict[str, Any] = field(default_factory=dict[str, Any])
    citations: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    answer_type: str | None = None  # assistant messages only
    flags: list[str] = field(default_factory=list[str])
    trace_id: str | None = None


def title_from(question: str) -> str:
    text = " ".join(question.split())
    return text if len(text) <= TITLE_CHARS else text[: TITLE_CHARS - 1].rstrip() + "…"


class ConversationRepository:
    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    def owns(self, conversation_id: uuid.UUID, session_id: str) -> bool:
        """True when the conversation exists and belongs to this session."""
        with translate_db_errors("conversation_owns"), self._connect() as conn:
            row = conn.execute(_OWNS, {"id": conversation_id, "session_id": session_id}).fetchone()
        return row is not None

    def save_message(self, message: StoredMessage, session_id: str, title: str | None = None) -> None:
        """Store a message and touch the conversation; with ``title`` the conversation is created first."""
        with translate_db_errors("save_message"), self._connect() as conn, conn.transaction():
            if title is not None:
                conn.execute(
                    _CREATE,
                    {"id": message.conversation_id, "session_id": session_id, "title": title_from(title)},
                )
            conn.execute(
                _ADD,
                {
                    "id": message.id,
                    "conversation_id": message.conversation_id,
                    "role": message.role,
                    "text": message.text,
                    "language": message.language,
                    "rewritten_question": message.rewritten_question,
                    "filters": Jsonb(message.filters),
                    "citations": Jsonb(message.citations),
                    "answer_type": message.answer_type,
                    "flags": message.flags,
                    "trace_id": message.trace_id,
                },
            )
            conn.execute(_TOUCH, {"id": message.conversation_id})

    def recent_turns(self, conversation_id: uuid.UUID, session_id: str, limit: int = 3) -> list[Turn]:
        """The last ``limit`` finished exchanges, oldest first.

        Only questions that got a real answer or a refusal count: small talk and errors say nothing
        about what a follow-up refers to. Empty when the conversation is not this session's.
        """
        with translate_db_errors("recent_turns"), self._connect() as conn:
            if conn.execute(_OWNS, {"id": conversation_id, "session_id": session_id}).fetchone() is None:
                return []
            rows = conn.execute(_RECENT, {"id": conversation_id, "limit": limit * 4}).fetchall()
        return _pair(list(reversed(rows)))[-limit:]

    def list_conversations(self, session_id: str, limit: int = MAX_LISTED) -> list[ConversationRow]:
        """The newest conversations of this session, most recently used first."""
        with translate_db_errors("list_conversations"), self._connect() as conn:
            rows = conn.execute(_LIST, {"session_id": session_id, "limit": min(limit, MAX_LISTED)}).fetchall()
        return [ConversationRow(r[0], r[1], r[2]) for r in rows]

    def get_conversation(self, conversation_id: uuid.UUID, session_id: str) -> ConversationDetail | None:
        """A conversation with all its messages; ``None`` when it is not this session's."""
        with translate_db_errors("get_conversation"), self._connect() as conn:
            head = conn.execute(_GET, {"id": conversation_id, "session_id": session_id}).fetchone()
            if head is None:
                return None
            rows = conn.execute(_MESSAGES, {"id": conversation_id}).fetchall()
        messages = [
            MessageRow(
                id=r[0],
                role=r[1],
                text=r[2],
                answer_type=r[3],
                language=r[4],
                rewritten_question=r[5],
                filters=dict(r[6] or {}),
                citations=list(r[7] or []),
                flags=list(r[8] or []),
                trace_id=r[9],
                created_at=r[10],
                rating=r[11],
            )
            for r in rows
        ]
        return ConversationDetail(ConversationRow(head[0], head[1], head[2]), messages)

    def rename(self, conversation_id: uuid.UUID, session_id: str, title: str) -> bool:
        with translate_db_errors("rename_conversation"), self._connect() as conn:
            result = conn.execute(_RENAME, {"id": conversation_id, "session_id": session_id, "title": title})
            return result.rowcount > 0

    def delete(self, conversation_id: uuid.UUID, session_id: str) -> bool:
        """Delete permanently (FR-UI-07: not hidden). Messages go with it; feedback keeps its rating."""
        with translate_db_errors("delete_conversation"), self._connect() as conn:
            result = conn.execute(_DELETE, {"id": conversation_id, "session_id": session_id})
            return result.rowcount > 0


def _pair(rows: list[tuple[Any, ...]]) -> list[Turn]:
    """Pair each user message with the assistant message after it (rows are oldest first)."""
    turns: list[Turn] = []
    question: tuple[str, str | None, str | None] | None = None
    for role, text, answer_type, language, rewritten in rows:
        if role == "user":
            question = (text, language, rewritten)
        elif question is not None and answer_type in ("answer", "refusal"):
            turns.append(Turn(question[0], text, question[1] or language, question[2]))
            question = None
        else:
            question = None
    return turns
