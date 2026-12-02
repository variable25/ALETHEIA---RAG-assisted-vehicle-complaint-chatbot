"""Retrieval metrics (FR-EVAL-03), at record level: any chunk of a record counts as that record."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


def dedupe_in_order(record_ids: Sequence[str]) -> list[str]:
    """Rank list at record level: the first appearance of a record keeps its place."""
    seen: set[str] = set()
    ranked: list[str] = []
    for record_id in record_ids:
        if record_id not in seen:
            seen.add(record_id)
            ranked.append(record_id)
    return ranked


def hit_at_k(retrieved: Sequence[str], expected: Sequence[str], k: int) -> float:
    """1.0 when any expected record is among the first ``k`` records, else 0.0."""
    top = set(dedupe_in_order(retrieved)[:k])
    return 1.0 if top & set(expected) else 0.0


def recall_at_k(retrieved: Sequence[str], expected: Sequence[str], k: int) -> float:
    """Share of the expected records found in the first ``k`` records."""
    wanted = set(expected)
    if not wanted:
        raise ValueError("recall needs at least one expected record")
    return len(set(dedupe_in_order(retrieved)[:k]) & wanted) / len(wanted)


def reciprocal_rank(retrieved: Sequence[str], expected: Sequence[str]) -> float:
    """1 / rank of the first expected record (0.0 when none is retrieved)."""
    wanted = set(expected)
    for rank, record_id in enumerate(dedupe_in_order(retrieved), start=1):
        if record_id in wanted:
            return 1.0 / rank
    return 0.0


@dataclass(frozen=True, slots=True)
class RetrievalScores:
    hit_at_1: float
    hit_at_5: float
    hit_at_10: float
    recall_at_10: float
    mrr: float


def score_question(retrieved: Sequence[str], expected: Sequence[str]) -> RetrievalScores:
    return RetrievalScores(
        hit_at_1=hit_at_k(retrieved, expected, 1),
        hit_at_5=hit_at_k(retrieved, expected, 5),
        hit_at_10=hit_at_k(retrieved, expected, 10),
        recall_at_10=recall_at_k(retrieved, expected, 10),
        mrr=reciprocal_rank(retrieved, expected),
    )


def mean_scores(rows: Sequence[RetrievalScores]) -> RetrievalScores:
    """Average over answerable questions (all zeros for an empty list)."""
    if not rows:
        return RetrievalScores(0.0, 0.0, 0.0, 0.0, 0.0)
    n = len(rows)
    return RetrievalScores(
        hit_at_1=sum(r.hit_at_1 for r in rows) / n,
        hit_at_5=sum(r.hit_at_5 for r in rows) / n,
        hit_at_10=sum(r.hit_at_10 for r in rows) / n,
        recall_at_10=sum(r.recall_at_10 for r in rows) / n,
        mrr=sum(r.mrr for r in rows) / n,
    )
