"""Request and SSE event payloads of ``POST /v1/chat`` (contracts/openapi.yaml)."""

from __future__ import annotations

import datetime
import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from aletheia_api.retrieval.models import Filters

Language = Literal["en", "de"]
AnswerType = Literal["answer", "refusal", "small_talk", "error"]
Flag = Literal["rerank_fallback", "invalid_citation", "regenerated", "sentence_removed", "cancelled"]
ErrorCodeName = Literal[
    "llm_timeout", "llm_unavailable", "no_matching_records", "spend_cap_reached", "internal_error"
]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: uuid.UUID | None = None
    question: str = Field(min_length=1, max_length=1000)
    filters: Filters | None = None
    ui_language: Language | None = None

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class SourceCard(BaseModel):
    n: int | None = None
    record_id: str
    type: Literal["recall", "complaint"]
    source_id: str
    title: str
    vehicle_summary: str
    components: list[str]
    date: datetime.date | None = None
    excerpt: str
    offsets: tuple[int, int]
    score: float | None = None


class Citation(BaseModel):
    n: int = Field(ge=1)
    record_id: str
    chunk_id: uuid.UUID
    offsets: tuple[int, int]


class MetaEvent(BaseModel):
    message_id: uuid.UUID
    conversation_id: uuid.UUID
    trace_id: str
    answer_language: Language
    rewritten_question: str | None = None
    filters: Filters | None = None


class TokenEvent(BaseModel):
    text: str


class NoSources(BaseModel):
    records_searched: int
    best_score: float | None = None
    threshold: float | None = None
    llm_called: bool = False
    nearest: list[SourceCard] = Field(default_factory=list[SourceCard])
    suggestions: list[str] = Field(default_factory=list[str], max_length=2)


class SourcesEvent(BaseModel):
    cited: list[SourceCard] = Field(default_factory=list[SourceCard])
    also_retrieved: list[SourceCard] = Field(default_factory=list[SourceCard])
    no_sources: NoSources | None = None


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    cost_eur: float


class DoneEvent(BaseModel):
    answer_type: AnswerType
    citations: list[Citation] = Field(default_factory=list[Citation])
    flags: list[Flag] = Field(default_factory=list[Flag])
    usage: Usage | None = None


class ErrorEvent(BaseModel):
    code: ErrorCodeName
    message: str
    trace_id: str | None = None
