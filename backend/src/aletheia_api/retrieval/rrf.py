"""Reciprocal rank fusion (FR-RET-02), a pure function."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import replace

from aletheia_api.retrieval.models import ScoredChunk


def fuse_rrf(
    lists: Sequence[Sequence[ScoredChunk]], k: int = 60, top_n: int | None = None
) -> list[ScoredChunk]:
    """Merge ranked lists (best first) into one: score = sum of ``1 / (k + rank)``, rank from 1.

    * A chunk appearing in several lists is merged by chunk id; only its first appearance inside
      one list counts.
    * Ties keep first-seen order (earlier list first, then earlier position), so the result is
      deterministic.
    * The input scores are ignored; only the order matters. Each result has ``source="fused"``
      and keeps the per-list rank and score of the lists whose chunks came from the vector
      (``source == "vector"``) or full-text (``source == "fts"``) search.
    """
    if k < 0:
        raise ValueError("k must not be negative")
    scores: dict[uuid.UUID, float] = {}
    merged: dict[uuid.UUID, ScoredChunk] = {}
    for items in lists:
        seen: set[uuid.UUID] = set()
        for position, chunk in enumerate(items):
            if chunk.chunk_id in seen:
                continue
            seen.add(chunk.chunk_id)
            rank = position + 1
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            base = merged.get(chunk.chunk_id, chunk)
            if chunk.source == "vector":
                base = replace(base, vector_rank=rank, vector_score=chunk.score)
            elif chunk.source == "fts":
                base = replace(base, fts_rank=rank, fts_score=chunk.score)
            merged[chunk.chunk_id] = base
    # dicts keep insertion order and sorted() is stable, so ties stay in first-seen order.
    order = sorted(scores, key=lambda cid: -scores[cid])
    if top_n is not None:
        order = order[: max(top_n, 0)]
    return [replace(merged[cid], score=scores[cid], source="fused") for cid in order]
