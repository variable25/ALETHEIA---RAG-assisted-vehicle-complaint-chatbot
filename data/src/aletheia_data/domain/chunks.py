"""Chunks and citations (class diagram 1; tables ``chunks`` and the ``messages.citations`` jsonb)."""

import re
from typing import Annotated, Final, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_serializer,
    field_validator,
    model_validator,
)

from .ids import require_canonical_record_id

_ELLIPSIS: Final = " …"
_SENTENCE_SPLIT: Final = re.compile(r"(?<=[.!?])\s+")

_NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Chunk(BaseModel):
    """A passage of a record's ``body_text`` (row of ``chunks``).

    ``start_offset`` / ``end_offset`` are character offsets into ``Record.body_text`` (the DDL
    ``offsets_valid`` CHECK: ``start_offset >= 0 AND end_offset > start_offset``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID
    record_id: str
    chunking_strategy: _NonBlank
    chunk_index: int = Field(ge=0)
    text: str
    start_offset: int = Field(ge=0)
    end_offset: int
    token_count: int = Field(ge=0)

    @field_validator("record_id")
    @classmethod
    def _valid_record_id(cls, value: str) -> str:
        return require_canonical_record_id(value)

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @model_validator(mode="after")
    def _offsets_valid(self) -> Self:
        if self.end_offset <= self.start_offset:
            raise ValueError("end_offset must be greater than start_offset")
        return self

    def excerpt(self, lines: int = 2, max_chars: int = 240) -> str:
        """Short preview of the chunk for source cards (FR-UI-05).

        Takes the first ``lines`` non-empty lines of the text. A chunk that is a single line (such as a
        complaint narrative) is split into sentences instead and the first ``lines`` sentences are used.
        Whitespace is collapsed and the pieces are joined with a space. When more text follows, or the
        result would exceed ``max_chars``, it is cut at a word boundary and ends with `` …``. The result is
        never longer than ``max_chars``.
        """
        if lines < 1:
            raise ValueError("lines must be at least 1")
        if max_chars < 8:
            raise ValueError("max_chars must be at least 8")
        units = [line.strip() for line in self.text.splitlines() if line.strip()]
        if len(units) == 1:
            units = [part for part in _SENTENCE_SPLIT.split(units[0]) if part]
        text = " ".join(" ".join(unit.split()) for unit in units[:lines])
        if len(units) <= lines and len(text) <= max_chars:
            return text
        budget = max_chars - len(_ELLIPSIS)
        if len(text) > budget:
            head = text[:budget]
            space = head.rfind(" ")
            if space > budget // 2:
                head = head[:space]
            text = head
        return text.rstrip(" ,;:-") + _ELLIPSIS


class Citation(BaseModel):
    """Pointer from an answer sentence to a passage of a source record.

    Stored in ``messages.citations`` as ``{n, record_id, chunk_id, offsets: [start, end]}``; ``offsets``
    is always serialised as a 2-item list (OpenAPI ``Citation``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n: int = Field(ge=1)
    record_id: str
    chunk_id: UUID
    offsets: tuple[int, int]

    @field_validator("record_id")
    @classmethod
    def _valid_record_id(cls, value: str) -> str:
        return require_canonical_record_id(value)

    @field_validator("offsets")
    @classmethod
    def _valid_offsets(cls, value: tuple[int, int]) -> tuple[int, int]:
        start, end = value
        if start < 0 or end <= start:
            raise ValueError("offsets must satisfy 0 <= start < end")
        return value

    @field_serializer("offsets")
    def _serialize_offsets(self, value: tuple[int, int]) -> list[int]:
        return [value[0], value[1]]
