"""Hybrid retriever (FR-RET-01, FR-RET-02; class diagram 2, ``HybridRetriever``).

Order of work for one question:

1. If the filters match no record, raise ``NoMatchingRecordsError`` before any embedding or search.
2. Campaign numbers in the question (``23V456000``) are looked up exactly; those chunks go first.
3. The vector search (query embedded through ``LLMClient``) and the full-text search run at the same
   time, each restricted to the allowed records; which of them run depends on the config's mode.
4. Reciprocal rank fusion merges the lists. The caller (BE-05) reranks and applies the threshold;
   nothing of that happens here.

Mode, list sizes, RRF k, strategy and embedding model all come from ``RetrievalSettings``, which the
caller takes from the active pipeline config.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Protocol

from aletheia_api.retrieval.campaign import extract_campaign_numbers
from aletheia_api.retrieval.models import (
    Filters,
    NoMatchingRecordsError,
    RetrievalError,
    RetrievalSettings,
    ScoredChunk,
)
from aletheia_api.retrieval.rrf import fuse_rrf

logger = logging.getLogger(__name__)


class ChunkStore(Protocol):
    """What the retriever needs from the database (implemented by ``ChunkRepository``)."""

    def allowed_exists(self, filters: Filters) -> bool: ...

    def vector_search(
        self,
        qvec: Sequence[float],
        filters: Filters,
        k: int,
        strategy: str,
        model: str,
        ef_search: int,
        max_scan_tuples: int,
    ) -> list[ScoredChunk]: ...

    def fulltext_search(
        self, q_en: str, filters: Filters, k: int, strategy: str, match_any: bool
    ) -> list[ScoredChunk]: ...

    def find_by_source_id(
        self, source_id: str, filters: Filters, strategy: str, limit: int
    ) -> list[ScoredChunk]: ...


class QueryEmbedder(Protocol):
    """The embedding half of ``LLMClient`` (C-02: all model calls go through it)."""

    async def aembed(self, texts: list[str]) -> list[list[float]]: ...


class HybridRetriever:
    def __init__(
        self,
        repo: ChunkStore,
        llm: QueryEmbedder,
        settings_provider: Callable[[], RetrievalSettings],
    ) -> None:
        self._repo = repo
        self._llm = llm
        self._settings_provider = settings_provider

    async def ensure_matching_records(self, filters: Filters) -> None:
        """Raise ``NoMatchingRecordsError`` when the filters match no record (UC-02 4a)."""
        if not await asyncio.to_thread(self._repo.allowed_exists, filters):
            raise NoMatchingRecordsError("no records match the filters")

    async def retrieve(
        self,
        q: str,
        q_en: str | None,
        filters: Filters,
        cfg: RetrievalSettings | None = None,
    ) -> list[ScoredChunk]:
        """Candidates for reranking, best first, at most ``cfg.rerank_candidates``.

        ``q`` is the standalone question (any language, embedded as is); ``q_en`` is its English
        translation for the full-text search (``None`` when the question is already English).
        Raises ``NoMatchingRecordsError`` when the filters match nothing and ``RetrievalError``
        when a search cannot run. A blank question returns an empty list.
        """
        cfg = cfg if cfg is not None else self._settings_provider()
        question = q.strip()
        if not question:
            return []
        started = time.perf_counter()

        # UC-02 4a: before any embedding, search or LLM call.
        if not await asyncio.to_thread(self._repo.allowed_exists, filters):
            raise NoMatchingRecordsError("no records match the filters")

        fts_query = q_en.strip() if q_en and q_en.strip() else question
        campaigns = extract_campaign_numbers(question, fts_query) if cfg.exact_match_boost else []
        run_vector = cfg.mode in ("vector", "hybrid")
        run_fts = cfg.mode in ("fts", "hybrid")

        exact, vector, fts = await asyncio.gather(
            self._exact(campaigns, filters, cfg),
            self._vector(question, filters, cfg) if run_vector else _empty(),
            self._fts(fts_query, filters, cfg) if run_fts else _empty(),
        )

        fused = fuse_rrf([vector, fts], k=cfg.rrf_k)
        result = _exact_first(exact, fused)[: cfg.rerank_candidates]
        logger.info(
            "retrieval_done",
            extra={
                "mode": cfg.mode,
                "vector_hits": len(vector),
                "fts_hits": len(fts),
                "exact_hits": len(exact),
                "returned": len(result),
                "duration_ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return result

    async def _exact(
        self, campaigns: list[str], filters: Filters, cfg: RetrievalSettings
    ) -> list[ScoredChunk]:
        if not campaigns:
            return []

        def lookup() -> list[ScoredChunk]:
            found: list[ScoredChunk] = []
            for number in campaigns:
                found.extend(
                    self._repo.find_by_source_id(number, filters, cfg.chunking_strategy, cfg.max_exact_chunks)
                )
            return found

        return await asyncio.to_thread(lookup)

    async def _vector(self, question: str, filters: Filters, cfg: RetrievalSettings) -> list[ScoredChunk]:
        vectors = await self._llm.aembed([question])
        if len(vectors) != 1:
            raise RetrievalError("the embedder did not return exactly one vector")
        return await asyncio.to_thread(
            self._repo.vector_search,
            vectors[0],
            filters,
            cfg.k_vector,
            cfg.chunking_strategy,
            cfg.embedding_model,
            cfg.hnsw_ef_search,
            cfg.hnsw_max_scan_tuples,
        )

    async def _fts(self, fts_query: str, filters: Filters, cfg: RetrievalSettings) -> list[ScoredChunk]:
        return await asyncio.to_thread(
            self._repo.fulltext_search,
            fts_query,
            filters,
            cfg.k_fts,
            cfg.chunking_strategy,
            cfg.fts_match == "any",
        )


async def _empty() -> list[ScoredChunk]:
    return []


def _exact_first(exact: list[ScoredChunk], fused: list[ScoredChunk]) -> list[ScoredChunk]:
    """Exact-match chunks first (FR-RET-02 AC 1), then the fused list without duplicates.

    An exact chunk that the searches also found keeps its per-list ranks for debugging.
    """
    if not exact:
        return fused
    by_id = {c.chunk_id: c for c in fused}
    placed: list[ScoredChunk] = []
    seen: set[object] = set()
    for chunk in exact:
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        hit = by_id.get(chunk.chunk_id)
        if hit is not None:
            chunk = replace(
                chunk,
                vector_rank=hit.vector_rank,
                fts_rank=hit.fts_rank,
                vector_score=hit.vector_score,
                fts_score=hit.fts_score,
            )
        placed.append(chunk)
    return placed + [c for c in fused if c.chunk_id not in seen]
