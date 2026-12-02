"""Conversation payloads (contracts/openapi.yaml ``ConversationSummary``, ``Message``, ``Conversation``)."""

from __future__ import annotations

import datetime
import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aletheia_api.api.schemas.chat import AnswerType, Citation, Language, SourceCard
from aletheia_api.retrieval.models import Filters


class ConversationSummary(BaseModel):
    id: uuid.UUID
    title: str = Field(max_length=60)
    updated_at: datetime.datetime


class Message(BaseModel):
    id: uuid.UUID
    role: Literal["user", "assistant"]
    text: str
    answer_type: AnswerType | None = None
    language: Language | None = None
    rewritten_question: str | None = None
    filters: Filters | None = None
    citations: list[Citation] = Field(default_factory=list[Citation])
    sources: list[SourceCard] = Field(default_factory=list[SourceCard])
    rating: Literal["up", "down"] | None = None
    trace_id: str | None = None
    created_at: datetime.datetime


class Conversation(ConversationSummary):
    messages: list[Message] = Field(default_factory=list[Message])


class RenameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=60)
