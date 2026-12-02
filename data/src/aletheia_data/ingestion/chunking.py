"""Chunking of record text, strategy ``default-v1`` (FR-ING-06).

* A **recall** is one chunk: the whole ``body_text`` (title, vehicles, components, defect, consequence,
  remedy).
* A **complaint** whose ``body_text`` has at most ``max_tokens`` tokens is one chunk.
* A longer complaint is split into chunks of at most ``max_tokens`` tokens that break only at sentence
  boundaries (or line breaks). Consecutive chunks share trailing sentences of at most ``overlap_tokens``
  tokens (the overlap is whole sentences, so it is "about" 50 tokens and never more). A single sentence longer
  than ``max_tokens`` is split at word boundaries, without overlap.

Every chunk is an exact slice of the parent text: ``body_text[start_offset:end_offset] == chunk.text``
(FR-ING-06 criterion 2). The first chunk of a complaint also holds the header lines (title, vehicles,
components) that ``body_text`` starts with; later chunks hold narrative only, because their text must be a
slice of the stored text. Metadata filters (make, model, year, component) work on the parent record.

Token counting
--------------
Tokens are counted with a simple tokenizer-independent rule: every run of word characters and every other
non-space character is one token (``_TOKEN``). It is deterministic, needs no model download and keeps the
chunker testable on any machine. Sub-word tokenizers (BGE-M3 uses XLM-R) produce somewhat more tokens for the
same text, but the embedder accepts up to 8,192 tokens, so a 500-"token" chunk is far inside its limit.
``token_count`` stores this count. Pass another ``count_tokens`` to use a real tokenizer.

Chunk IDs
---------
``chunk_id`` is a UUIDv5 of (record ID, strategy, index, text). The same text gives the same ID (a rerun is
a no-op), and changed text gives new IDs, so the old chunk IDs disappear (FR-ING-05 criterion 2).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final
from uuid import NAMESPACE_URL, UUID, uuid5

from aletheia_data.domain.chunks import Chunk
from aletheia_data.domain.records import Complaint, Recall, Record

_TOKEN: Final = re.compile(r"\w+|[^\w\s]")
_BOUNDARY: Final = re.compile(r"(?<=[.!?])[ \t]+|[ \t]*\n\s*")
_WORD: Final = re.compile(r"\S+")

TokenCounter = Callable[[str], int]

_ID_NAMESPACE: Final = uuid5(NAMESPACE_URL, "https://aletheia.local/chunk")


def count_tokens(text: str) -> int:
    """Number of tokens by the rule in the module docs."""
    return len(_TOKEN.findall(text))


@dataclass(frozen=True, slots=True)
class ChunkingStrategy:
    """Parameters of a chunking strategy (the ``name`` is stored with every chunk)."""

    name: str
    max_tokens: int = 500
    overlap_tokens: int = 50

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("strategy name must not be blank")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if not 0 <= self.overlap_tokens < self.max_tokens:
            raise ValueError("overlap_tokens must be at least 0 and less than max_tokens")


DEFAULT_V1: Final = ChunkingStrategy(name="default-v1", max_tokens=500, overlap_tokens=50)


def chunk_id(record_id: str, strategy: str, index: int, text: str) -> UUID:
    """Deterministic chunk ID (see the module docs)."""
    return uuid5(_ID_NAMESPACE, f"{record_id}\x1f{strategy}\x1f{index}\x1f{text}")


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every sentence or line of ``text`` (separators excluded, blanks dropped)."""
    spans: list[tuple[int, int]] = []
    position = 0
    for match in _BOUNDARY.finditer(text):
        if text[position : match.start()].strip():
            spans.append((position, match.start()))
        position = match.end()
    if text[position:].strip():
        spans.append((position, len(text.rstrip())))
    return spans


def _split_long(text: str, span: tuple[int, int], limit: int, counter: TokenCounter) -> list[tuple[int, int]]:
    """Split one over-long sentence at word boundaries into pieces of at most ``limit`` tokens."""
    start, end = span
    pieces: list[tuple[int, int]] = []
    piece_start = piece_end = -1
    used = 0
    for word in _WORD.finditer(text, start, end):
        size = counter(word.group(0))
        if piece_start >= 0 and used + size > limit:
            pieces.append((piece_start, piece_end))
            piece_start, used = -1, 0
        if piece_start < 0:
            piece_start = word.start()
        piece_end = word.end()
        used += size
    if piece_start >= 0:
        pieces.append((piece_start, piece_end))
    return pieces


def _units(text: str, strategy: ChunkingStrategy, counter: TokenCounter) -> list[tuple[int, int, int]]:
    """Sentence units as ``(start, end, tokens)``; over-long sentences are already split."""
    units: list[tuple[int, int, int]] = []
    for span in _sentence_spans(text):
        size = counter(text[span[0] : span[1]])
        if size <= strategy.max_tokens:
            units.append((span[0], span[1], size))
            continue
        for piece in _split_long(text, span, strategy.max_tokens, counter):
            units.append((piece[0], piece[1], counter(text[piece[0] : piece[1]])))
    return units


def chunk_spans(
    text: str, strategy: ChunkingStrategy = DEFAULT_V1, counter: TokenCounter = count_tokens
) -> list[tuple[int, int]]:
    """Character spans ``(start, end)`` of the chunks of ``text`` (complaint rules of the module docs)."""
    if not text.strip():
        return []
    if counter(text) <= strategy.max_tokens:
        start = len(text) - len(text.lstrip())
        return [(start, len(text.rstrip()))]
    units = _units(text, strategy, counter)
    spans: list[tuple[int, int]] = []
    first = 0
    while first < len(units):
        last = first
        total = units[first][2]
        while last + 1 < len(units) and total + units[last + 1][2] <= strategy.max_tokens:
            last += 1
            total += units[last][2]
        spans.append((units[first][0], units[last][1]))
        if last + 1 >= len(units):
            break
        # Next chunk starts with the trailing sentences of this one that fit in the overlap budget.
        next_first = last + 1
        overlap = 0
        while next_first - 1 > first and overlap + units[next_first - 1][2] <= strategy.overlap_tokens:
            next_first -= 1
            overlap += units[next_first][2]
        first = next_first
    return spans


def chunk_record(
    record: Record, strategy: ChunkingStrategy = DEFAULT_V1, counter: TokenCounter = count_tokens
) -> list[Chunk]:
    """Chunks of one record under ``strategy`` (a recall is one chunk, a complaint by token budget)."""
    text = record.text_for_chunking()
    if isinstance(record, Recall):
        start = len(text) - len(text.lstrip())
        spans = [(start, len(text.rstrip()))] if text.strip() else []
    elif isinstance(record, Complaint):
        spans = chunk_spans(text, strategy, counter)
    else:  # pragma: no cover - Record is abstract
        raise TypeError(f"cannot chunk {type(record).__name__}")
    chunks: list[Chunk] = []
    for index, (start, end) in enumerate(spans):
        piece = text[start:end]
        chunks.append(
            Chunk(
                id=chunk_id(record.id, strategy.name, index, piece),
                record_id=record.id,
                chunking_strategy=strategy.name,
                chunk_index=index,
                text=piece,
                start_offset=start,
                end_offset=end,
                token_count=counter(piece),
            )
        )
    return chunks
