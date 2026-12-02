"""Reranking and the relevance threshold (FR-RET-03, FR-RET-04; class diagram 2, ``Reranker`` step).

``RerankStage.run`` takes the candidates of ``HybridRetriever`` (at most ``rerank_candidates``, 30 by
default) and returns the chunks for generation plus the decision whether to refuse before any LLM call.

1. **Rerank** (``reranker_on``): a cross-encoder scores every candidate against the question and the
   best ``rerank_top_n`` (6 by default, 3 to 10) go on. The call has a time limit
   (``rerank_timeout_s``, 2 s). When the reranker fails, is not configured, times out or is still busy
   with earlier timed-out calls, the **fused order** is used instead and ``rerank_fallback`` is set
   (FR-RET-03 AC 2, NFR-AVL-02). Answers keep flowing.
2. **Threshold** (FR-RET-04): the best score is compared with the config.
   * reranker scores (0..1): ``relevance_threshold``;
   * no reranker score (reranker off or fallback): the best cosine similarity of the candidates
     against ``similarity_threshold``. Full-text-only runs have no similarity, so the threshold
     cannot judge them and does not refuse (an empty candidate list still does).
   Below the threshold the result says ``refuse``: the caller returns the refusal response without
   calling the LLM (BE-11), and the result then carries no chunks.
3. **Exact campaign match.** Chunks found by campaign number (``source == "exact"``) are placed first
   whatever the reranker thinks of the bare number, and they bypass the threshold: the user asked for
   that record and it exists (FR-RET-02 AC 1).

The reranker runs in a worker thread and a thread cannot be cancelled, so a timed-out call may keep
running. ``max_inflight`` limits how many may pile up; beyond it new questions fall back at once.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from aletheia_model import BgeReranker, Reranker, Scored

from aletheia_api.retrieval.models import RetrievalSettings, ScoredChunk

logger = logging.getLogger(__name__)

RefusalReason = Literal["no_candidates", "below_threshold"]
ScoreKind = Literal["rerank", "similarity", "none"]
FallbackReason = Literal["timeout", "error", "busy", "invalid_result"]

DEFAULT_MAX_INFLIGHT = 2


class ChunkReranker(Protocol):
    """The rerank half of ``LLMClient`` (C-02: all model calls go through it)."""

    async def arerank(self, query: str, docs: list[str], n: int) -> list[Scored]: ...


@dataclass(frozen=True, slots=True)
class RankedContext:
    """Outcome of the rerank stage.

    ``chunks`` are the sources for generation, best first, at most ``rerank_top_n``; empty when
    ``refuse`` is true. ``best_score`` is on the ``score_kind`` scale and ``threshold`` is the value
    it was compared with (both ``None`` when no threshold applied).
    """

    chunks: list[ScoredChunk]
    refuse: bool
    reason: RefusalReason | None
    best_score: float | None
    score_kind: ScoreKind
    threshold: float | None
    reranked: bool
    rerank_fallback: bool
    fallback_reason: FallbackReason | None
    duration_ms: int


# What goes between a recall's chunk text and its full vehicle list when the reranker reads it.
VEHICLES_SEPARATOR = chr(10) + "All vehicles: "


class _FallbackError(Exception):
    def __init__(self, reason: FallbackReason) -> None:
        super().__init__(reason)
        self.reason: FallbackReason = reason


class RerankStage:
    def __init__(
        self,
        llm: ChunkReranker,
        max_inflight: int = DEFAULT_MAX_INFLIGHT,
        clock: Callable[[], float] = time.perf_counter,
        vehicle_lines: Callable[[list[str]], dict[str, str]] | None = None,
    ) -> None:
        if max_inflight < 1:
            raise ValueError("max_inflight must be at least 1")
        self._llm = llm
        self._vehicle_lines = vehicle_lines
        self._max_inflight = max_inflight
        self._clock = clock
        self._inflight = 0

    async def run(
        self, question: str, candidates: list[ScoredChunk], cfg: RetrievalSettings
    ) -> RankedContext:
        started = self._clock()
        if not candidates:
            return self._finish(
                started, chunks=[], refuse=True, reason="no_candidates", kind="none", threshold=None
            )

        top_n = cfg.rerank_top_n
        exact = [c for c in candidates if c.source == "exact"]
        reranked = False
        fallback: FallbackReason | None = None
        scored: list[ScoredChunk] = []

        if cfg.reranker_on:
            try:
                scored = await self._rerank(question, candidates, cfg)
                reranked = True
            except _FallbackError as exc:
                fallback = exc.reason
                logger.warning("rerank_fallback", extra={"reason": exc.reason, "candidates": len(candidates)})

        if reranked:
            score_kind: ScoreKind = "rerank"
            best: float | None = max(c.rerank_score or 0.0 for c in scored)
            threshold: float | None = cfg.relevance_threshold
            ordered = _exact_first(exact, scored)
        else:
            similarities = [c.vector_score for c in candidates if c.vector_score is not None]
            score_kind = "similarity" if similarities else "none"
            best = max(similarities) if similarities else None
            threshold = cfg.similarity_threshold if similarities else None
            ordered = candidates  # already: exact chunks first, then the fused order

        refuse = best is not None and threshold is not None and best < threshold and not exact
        return self._finish(
            started,
            chunks=[] if refuse else ordered[:top_n],
            refuse=refuse,
            reason="below_threshold" if refuse else None,
            best=best,
            kind=score_kind,
            threshold=threshold,
            reranked=reranked,
            fallback_reason=fallback,
        )

    # -- internals ------------------------------------------------------------------------------

    def _finish(
        self,
        started: float,
        *,
        chunks: list[ScoredChunk],
        refuse: bool,
        reason: RefusalReason | None,
        kind: ScoreKind,
        threshold: float | None,
        best: float | None = None,
        reranked: bool = False,
        fallback_reason: FallbackReason | None = None,
    ) -> RankedContext:
        fell_back = fallback_reason is not None
        result = RankedContext(
            chunks=chunks,
            refuse=refuse,
            reason=reason,
            best_score=best,
            score_kind=kind,
            threshold=threshold,
            reranked=reranked,
            rerank_fallback=fell_back,
            fallback_reason=fallback_reason,
            duration_ms=round((self._clock() - started) * 1000),
        )
        logger.info(
            "rerank_stage_done",
            extra={
                "refuse": refuse,
                "reason": reason,
                "best_score": best,
                "score_kind": kind,
                "threshold": threshold,
                "reranked": reranked,
                "rerank_fallback": fell_back,
                "returned": len(chunks),
                "duration_ms": result.duration_ms,
            },
        )
        return result

    async def _rerank(
        self, question: str, candidates: list[ScoredChunk], cfg: RetrievalSettings
    ) -> list[ScoredChunk]:
        """All candidates with ``rerank_score`` set, best first. Raises ``_FallbackError``."""
        if self._inflight >= self._max_inflight:
            raise _FallbackError("busy")
        docs = await self._documents(candidates, cfg.rerank_vehicle_list)
        self._inflight += 1
        # ensure_future (not wait_for) so a timeout does not cancel the task: the worker thread keeps
        # running anyway, and the in-flight count must stay accurate until it really ends.
        task = asyncio.ensure_future(self._llm.arerank(question, docs, len(docs)))
        task.add_done_callback(self._call_finished)
        done, _ = await asyncio.wait({task}, timeout=cfg.rerank_timeout_s)
        if not done:
            raise _FallbackError("timeout")
        try:
            pairs = task.result()
        except Exception as exc:
            logger.warning("rerank_failed", extra={"error": type(exc).__name__})
            raise _FallbackError("error") from exc
        return _apply_scores(candidates, pairs)

    async def _documents(self, candidates: list[ScoredChunk], with_vehicles: bool) -> list[str]:
        """What the reranker reads per candidate: the chunk text plus, for recalls, the full vehicle list.

        A recall chunk shows only its first vehicles ("... +16 more"), so without the list a recall that
        covers the Mercedes G 550 scores low for a question about the G 550.
        """
        if self._vehicle_lines is None or not with_vehicles:
            return [c.text for c in candidates]
        recalls = [c.record_id for c in candidates if c.record_id.startswith("recall:")]
        try:
            lines = await asyncio.to_thread(self._vehicle_lines, recalls)
        except Exception:  # the extra text is an improvement, never a reason to fail the question
            logger.warning("vehicle_lines_unavailable")
            return [c.text for c in candidates]
        return [
            f"{c.text}{VEHICLES_SEPARATOR}{lines[c.record_id]}" if c.record_id in lines else c.text
            for c in candidates
        ]

    def _call_finished(self, task: asyncio.Future[list[Scored]]) -> None:
        self._inflight -= 1
        if not task.cancelled():
            task.exception()  # mark a late failure as retrieved so asyncio does not complain


def _apply_scores(candidates: list[ScoredChunk], pairs: list[Scored]) -> list[ScoredChunk]:
    """Chunks in the reranker's order with their score; raises when the result is unusable."""
    seen: set[int] = set()
    out: list[ScoredChunk] = []
    for index, score in pairs:
        if not 0 <= index < len(candidates) or index in seen or not math.isfinite(score):
            raise _FallbackError("invalid_result")
        seen.add(index)
        out.append(replace(candidates[index], rerank_score=float(score)))
    if not out:
        raise _FallbackError("invalid_result")
    return out


def _exact_first(exact: list[ScoredChunk], scored: list[ScoredChunk]) -> list[ScoredChunk]:
    """Exact-match chunks first (with their rerank score), then the others in reranker order."""
    if not exact:
        return scored
    exact_ids = {c.chunk_id for c in exact}
    by_id = {c.chunk_id: c for c in scored}
    head = [by_id.get(c.chunk_id, c) for c in exact]
    return head + [c for c in scored if c.chunk_id not in exact_ids]


def create_reranker(cfg: RetrievalSettings) -> Reranker | None:
    """The reranker for ``LLMClient``: ``None`` when the config switches reranking off.

    The device comes from ``reranker_device`` (``auto``, ``cpu`` or ``cuda``). It is read when the
    reranker is built, so a changed device takes effect at the next start. The model loads on first use.
    """
    if not cfg.reranker_on:
        return None
    return BgeReranker(device=cfg.reranker_device)
