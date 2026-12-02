"""Reciprocal rank fusion (FR-RET-02)."""

from __future__ import annotations

import uuid

import pytest
from aletheia_api.retrieval.models import ChunkSource, ScoredChunk
from aletheia_api.retrieval.rrf import fuse_rrf


def cid(n: int) -> uuid.UUID:
    return uuid.UUID(int=n)


def chunk(n: int, source: ChunkSource = "vector", score: float = 0.5) -> ScoredChunk:
    return ScoredChunk(chunk_id=cid(n), record_id=f"recall:R{n}", score=score, source=source)


def test_FR_RET_02_rrf_hand_computed() -> None:
    vector = [chunk(1, "vector"), chunk(2, "vector"), chunk(3, "vector")]
    fts = [chunk(2, "fts"), chunk(4, "fts"), chunk(1, "fts")]

    fused = fuse_rrf([vector, fts], k=60)

    # chunk 1: rank 1 + rank 3 = 1/61 + 1/63;  chunk 2: rank 2 + rank 1 = 1/62 + 1/61
    # chunk 3: rank 3 only = 1/63;             chunk 4: rank 2 only = 1/62
    expected = {
        2: 1 / 62 + 1 / 61,
        1: 1 / 61 + 1 / 63,
        4: 1 / 62,
        3: 1 / 63,
    }
    assert [c.chunk_id for c in fused] == [cid(2), cid(1), cid(4), cid(3)]
    for c in fused:
        n = c.chunk_id.int
        assert c.score == pytest.approx(expected[n], abs=1e-12)
        assert c.source == "fused"
    # numbers checked by hand: 0.032522..., 0.032266..., 0.016129..., 0.015873...
    assert fused[0].score == pytest.approx(0.0325224748, abs=1e-9)
    assert fused[3].score == pytest.approx(0.0158730159, abs=1e-9)


def test_FR_RET_02_rrf_keeps_per_list_ranks_for_debugging() -> None:
    vector = [chunk(1, "vector", 0.9), chunk(2, "vector", 0.8)]
    fts = [chunk(2, "fts", 7.5)]

    by_id = {c.chunk_id: c for c in fuse_rrf([vector, fts])}

    assert (by_id[cid(1)].vector_rank, by_id[cid(1)].fts_rank) == (1, None)
    assert (by_id[cid(2)].vector_rank, by_id[cid(2)].fts_rank) == (2, 1)
    assert by_id[cid(2)].vector_score == 0.8
    assert by_id[cid(2)].fts_score == 7.5


def test_FR_RET_02_rrf_k_changes_scores() -> None:
    fused = fuse_rrf([[chunk(1)]], k=10)
    assert fused[0].score == pytest.approx(1 / 11)


def test_FR_RET_02_rrf_dedupes_and_stable_ties() -> None:
    # A repeated chunk inside one list counts once (first position).
    fused = fuse_rrf([[chunk(1), chunk(2), chunk(1)]], k=60)
    assert [c.chunk_id for c in fused] == [cid(1), cid(2)]
    assert fused[0].score == pytest.approx(1 / 61)

    # Equal scores: first-seen order (earlier list, earlier position) decides, every time.
    tie_a = [chunk(7, "vector")]
    tie_b = [chunk(5, "fts")]
    for _ in range(3):
        assert [c.chunk_id for c in fuse_rrf([tie_a, tie_b])] == [cid(7), cid(5)]
        assert [c.chunk_id for c in fuse_rrf([tie_b, tie_a])] == [cid(5), cid(7)]


def test_FR_RET_02_rrf_top_n_and_empty_inputs() -> None:
    lists = [[chunk(i) for i in range(1, 6)]]
    assert [c.chunk_id.int for c in fuse_rrf(lists, top_n=2)] == [1, 2]
    assert fuse_rrf(lists, top_n=0) == []
    assert fuse_rrf([]) == []
    assert fuse_rrf([[], []]) == []


def test_FR_RET_02_rrf_rejects_negative_k() -> None:
    with pytest.raises(ValueError):
        fuse_rrf([[chunk(1)]], k=-1)
