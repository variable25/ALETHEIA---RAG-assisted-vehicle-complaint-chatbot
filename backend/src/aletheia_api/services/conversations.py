"""Conversation list, detail, rename and delete (FR-UI-07, NFR-PRIV-01).

Everything is scoped by the session ID. A conversation of another session looks exactly like one that
does not exist (``None`` / ``False``), so IDs cannot be probed. The sources of an old answer are rebuilt from
its stored citations: the record details and the cited passage are read again, so nothing but the citation
(record, chunk, offsets) has to be kept in the message.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Protocol

from pydantic import ValidationError

from aletheia_api.api.schemas.chat import Citation, SourceCard
from aletheia_api.api.schemas.conversations import Conversation, ConversationSummary, Message
from aletheia_api.generation.redacted import drop_redacted_sentences
from aletheia_api.repositories.conversation_repo import (
    ConversationDetail,
    ConversationRow,
    MessageRow,
)
from aletheia_api.repositories.record_repo import RecordInfo
from aletheia_api.retrieval.models import Filters, ScoredChunk

EXCERPT_CHARS = 160


class ConversationData(Protocol):
    def list_conversations(self, session_id: str, limit: int = ...) -> list[ConversationRow]: ...

    def get_conversation(self, conversation_id: uuid.UUID, session_id: str) -> ConversationDetail | None: ...

    def rename(self, conversation_id: uuid.UUID, session_id: str, title: str) -> bool: ...

    def delete(self, conversation_id: uuid.UUID, session_id: str) -> bool: ...


class RecordData(Protocol):
    def get_infos(self, record_ids: list[str]) -> dict[str, RecordInfo]: ...


class ChunkData(Protocol):
    def get_chunks(self, chunk_ids: list[uuid.UUID]) -> dict[uuid.UUID, ScoredChunk]: ...


def _excerpt(text: str) -> str:
    flat = " ".join(drop_redacted_sentences(text).split())
    return flat if len(flat) <= EXCERPT_CHARS else flat[: EXCERPT_CHARS - 1].rstrip() + "…"


class ConversationsService:
    def __init__(self, conversations: ConversationData, records: RecordData, chunks: ChunkData) -> None:
        self._conversations = conversations
        self._records = records
        self._chunks = chunks

    async def list(self, session_id: str) -> list[ConversationSummary]:
        rows = await asyncio.to_thread(self._conversations.list_conversations, session_id)
        return [ConversationSummary(id=r.id, title=r.title, updated_at=r.updated_at) for r in rows]

    async def get(self, conversation_id: uuid.UUID, session_id: str) -> Conversation | None:
        detail = await asyncio.to_thread(self._conversations.get_conversation, conversation_id, session_id)
        if detail is None:
            return None
        citations = {m.id: _citations(m) for m in detail.messages}
        record_ids = list({c.record_id for cs in citations.values() for c in cs})
        chunk_ids = list({c.chunk_id for cs in citations.values() for c in cs})
        infos, chunks = await asyncio.gather(
            asyncio.to_thread(self._records.get_infos, record_ids),
            asyncio.to_thread(self._chunks.get_chunks, chunk_ids),
        )
        head = detail.conversation
        return Conversation(
            id=head.id,
            title=head.title,
            updated_at=head.updated_at,
            messages=[_message(m, citations[m.id], infos, chunks) for m in detail.messages],
        )

    async def rename(self, conversation_id: uuid.UUID, session_id: str, title: str) -> bool:
        return await asyncio.to_thread(self._conversations.rename, conversation_id, session_id, title.strip())

    async def delete(self, conversation_id: uuid.UUID, session_id: str) -> bool:
        return await asyncio.to_thread(self._conversations.delete, conversation_id, session_id)


def _citations(message: MessageRow) -> list[Citation]:
    out: list[Citation] = []
    for raw in message.citations:
        try:
            out.append(Citation.model_validate(raw))
        except ValidationError:
            continue  # a damaged entry is skipped, never shown wrong
    return out


def _message(
    row: MessageRow,
    citations: list[Citation],
    infos: dict[str, RecordInfo],
    chunks: dict[uuid.UUID, ScoredChunk],
) -> Message:
    sources: list[SourceCard] = []
    for citation in citations:
        info = infos.get(citation.record_id)
        if info is None:  # the record was removed by a later ingestion: the citation stays, the card goes
            continue
        chunk = chunks.get(citation.chunk_id)
        sources.append(
            SourceCard(
                n=citation.n,
                record_id=info.record_id,
                type="recall" if info.type == "recall" else "complaint",
                source_id=info.source_id,
                title=info.title,
                vehicle_summary=info.vehicle_summary,
                components=info.components,
                date=info.date,
                excerpt=_excerpt(chunk.text) if chunk is not None else "",
                offsets=citation.offsets,
            )
        )
    return Message(
        id=row.id,
        role="assistant" if row.role == "assistant" else "user",
        text=row.text,
        answer_type=row.answer_type,  # type: ignore[arg-type]
        language=row.language,  # type: ignore[arg-type]
        rewritten_question=row.rewritten_question,
        filters=Filters.model_validate(row.filters) if row.filters else None,
        citations=citations,
        sources=sources,
        rating=row.rating,  # type: ignore[arg-type]
        trace_id=row.trace_id,
        created_at=row.created_at,
    )
