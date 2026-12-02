"""HybridRetriever with a fake repository and a fake embedder (FR-RET-01, FR-RET-02)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest
from aletheia_api.retrieval.hybrid import HybridRetriever
from aletheia_api.retrieval.models import (
    ChunkSource,
    Filters,
    NoMatchingRecordsError,
    RetrievalError,
    RetrievalSettings,
    ScoredChunk,
)


def cid(n: int) -> uuid.UUID:
    return uuid.UUID(int=n)


def chunk(n: int, source: ChunkSource, record: str | None = None) -> ScoredChunk:
    return ScoredChunk(chunk_id=cid(n), record_id=record or f"recall:R{n}", score=0.5, source=source)


@dataclass
class FakeRepo:
    allowed: bool = True
    vector_hits: list[ScoredChunk] = field(default_factory=list)
    fts_hits: list[ScoredChunk] = field(default_factory=list)
    exact_hits: dict[str, list[ScoredChunk]] = field(default_factory=dict)
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def allowed_exists(self, filters: Filters) -> bool:
        self.calls.append(("allowed_exists", {"filters": filters}))
        return self.allowed

    def vector_search(
        self,
        qvec: Sequence[float],
        filters: Filters,
        k: int,
        strategy: str,
        model: str,
        ef_search: int,
        max_scan_tuples: int,
    ) -> list[ScoredChunk]:
        self.calls.append(
            (
                "vector_search",
                {
                    "qvec": list(qvec),
                    "filters": filters,
                    "k": k,
                    "strategy": strategy,
                    "model": model,
                    "ef_search": ef_search,
                    "max_scan_tuples": max_scan_tuples,
                },
            )
        )
        return self.vector_hits[:k]

    def fulltext_search(
        self, q_en: str, filters: Filters, k: int, strategy: str, match_any: bool
    ) -> list[ScoredChunk]:
        self.calls.append(
            (
                "fulltext_search",
                {"q_en": q_en, "filters": filters, "k": k, "strategy": strategy, "match_any": match_any},
            )
        )
        return self.fts_hits[:k]

    def find_by_source_id(
        self, source_id: str, filters: Filters, strategy: str, limit: int
    ) -> list[ScoredChunk]:
        self.calls.append(
            (
                "find_by_source_id",
                {"source_id": source_id, "filters": filters, "strategy": strategy, "limit": limit},
            )
        )
        return self.exact_hits.get(source_id, [])[:limit]

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def args(self, name: str) -> dict[str, Any]:
        return next(a for n, a in self.calls if n == name)


class FakeEmbedder:
    def __init__(self, vectors: list[list[float]] | None = None) -> None:
        self.texts: list[list[str]] = []
        self._vectors = vectors

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        self.texts.append(texts)
        return self._vectors if self._vectors is not None else [[0.1, 0.2, 0.3] for _ in texts]


def make_retriever(
    repo: FakeRepo, embedder: FakeEmbedder | None = None, cfg: RetrievalSettings | None = None
) -> tuple[HybridRetriever, FakeEmbedder]:
    embedder = embedder or FakeEmbedder()
    default = cfg or RetrievalSettings()
    return HybridRetriever(repo, embedder, lambda: default), embedder


async def test_FR_RET_01_empty_filter_set_raises_before_any_search() -> None:
    repo = FakeRepo(allowed=False, vector_hits=[chunk(1, "vector")], fts_hits=[chunk(2, "fts")])
    retriever, embedder = make_retriever(repo)

    with pytest.raises(NoMatchingRecordsError):
        await retriever.retrieve("brake failure", None, Filters(make="FORD", model="NOPE"))

    assert repo.names() == ["allowed_exists"]  # no search, no exact lookup
    assert embedder.texts == []  # no embedding call


async def test_FR_RET_01_filters_are_passed_to_both_searches() -> None:
    filters = Filters(make="ford", model="F-150", year_from=2020, year_to=2022, components=["Brakes"])
    repo = FakeRepo(vector_hits=[chunk(1, "vector")], fts_hits=[chunk(2, "fts")])
    retriever, _ = make_retriever(repo)

    await retriever.retrieve("brake failure", None, filters)

    assert repo.args("vector_search")["filters"] is filters
    assert repo.args("fulltext_search")["filters"] is filters
    assert filters.make == "FORD"  # normalised to the stored canonical form


async def test_FR_RET_02_campaign_number_ranked_first() -> None:
    exact = [chunk(90, "exact", "recall:23V456000"), chunk(91, "exact", "recall:23V456000")]
    repo = FakeRepo(
        vector_hits=[chunk(1, "vector"), chunk(90, "vector", "recall:23V456000")],
        fts_hits=[chunk(2, "fts"), chunk(1, "fts")],
        exact_hits={"23V456000": exact},
    )
    retriever, _ = make_retriever(repo)

    result = await retriever.retrieve("recall 23V456000", None, Filters())

    assert [c.chunk_id.int for c in result[:2]] == [90, 91]
    assert [c.source for c in result[:2]] == ["exact", "exact"]
    assert result[0].vector_rank == 2  # found by the vector search too: debug rank kept
    assert [c.chunk_id.int for c in result[2:]] == [1, 2]  # no duplicate of chunk 90
    assert repo.args("find_by_source_id")["source_id"] == "23V456000"


async def test_FR_RET_02_exact_match_respects_filters_and_strategy_from_config() -> None:
    filters = Filters(make="FORD")
    cfg = RetrievalSettings(chunking_strategy="alt-v2", max_exact_chunks=2)
    repo = FakeRepo(exact_hits={"23V456000": [chunk(i, "exact") for i in range(10, 15)]})
    retriever, _ = make_retriever(repo, cfg=cfg)

    result = await retriever.retrieve("recall 23V456000", None, filters)

    call = repo.args("find_by_source_id")
    assert (call["filters"], call["strategy"], call["limit"]) == (filters, "alt-v2", 2)
    assert len([c for c in result if c.source == "exact"]) == 2


async def test_FR_RET_02_exact_lookup_can_be_switched_off_in_config() -> None:
    repo = FakeRepo(exact_hits={"23V456000": [chunk(90, "exact")]}, fts_hits=[chunk(2, "fts")])
    retriever, _ = make_retriever(repo, cfg=RetrievalSettings(exact_match_boost=False))

    result = await retriever.retrieve("recall 23V456000", None, Filters())

    assert "find_by_source_id" not in repo.names()
    assert all(c.source != "exact" for c in result)


async def test_FR_RET_02_unknown_campaign_number_changes_nothing() -> None:
    repo = FakeRepo(vector_hits=[chunk(1, "vector")], fts_hits=[chunk(2, "fts")])
    retriever, _ = make_retriever(repo)

    result = await retriever.retrieve("recall 23V999000", None, Filters())

    assert repo.names().count("find_by_source_id") == 1
    assert {c.chunk_id.int for c in result} == {1, 2}


async def test_FR_RET_02_mode_hybrid_runs_both_searches_and_fuses() -> None:
    repo = FakeRepo(
        vector_hits=[chunk(1, "vector"), chunk(2, "vector")], fts_hits=[chunk(2, "fts"), chunk(3, "fts")]
    )
    retriever, embedder = make_retriever(repo, cfg=RetrievalSettings(mode="hybrid"))

    result = await retriever.retrieve("brake failure", None, Filters())

    assert {"vector_search", "fulltext_search"} <= set(repo.names())
    assert embedder.texts == [["brake failure"]]
    assert [c.chunk_id.int for c in result] == [2, 1, 3]  # chunk 2 is in both lists
    assert all(c.source == "fused" for c in result)


async def test_FR_RET_02_mode_vector_only_runs_expected_searches() -> None:
    repo = FakeRepo(vector_hits=[chunk(1, "vector")], fts_hits=[chunk(2, "fts")])
    retriever, embedder = make_retriever(repo, cfg=RetrievalSettings(mode="vector"))

    result = await retriever.retrieve("brake failure", None, Filters())

    assert "fulltext_search" not in repo.names()
    assert "vector_search" in repo.names()
    assert len(embedder.texts) == 1
    assert [c.chunk_id.int for c in result] == [1]


async def test_FR_RET_02_mode_fts_only_runs_expected_searches_without_embedding() -> None:
    repo = FakeRepo(vector_hits=[chunk(1, "vector")], fts_hits=[chunk(2, "fts")])
    retriever, embedder = make_retriever(repo, cfg=RetrievalSettings(mode="fts"))

    result = await retriever.retrieve("brake failure", None, Filters())

    assert "vector_search" not in repo.names()
    assert "fulltext_search" in repo.names()
    assert embedder.texts == []
    assert [c.chunk_id.int for c in result] == [2]


async def test_FR_RET_02_list_sizes_come_from_config() -> None:
    cfg = RetrievalSettings(
        k_vector=7,
        k_fts=9,
        rrf_k=10,
        rerank_candidates=3,
        rerank_top_n=3,
        chunking_strategy="alt-v2",
        embedding_model="other-model",
        hnsw_ef_search=77,
        hnsw_max_scan_tuples=5000,
        fts_match="all",
    )
    repo = FakeRepo(
        vector_hits=[chunk(i, "vector") for i in range(1, 20)],
        fts_hits=[chunk(i, "fts") for i in range(20, 40)],
    )
    retriever, _ = make_retriever(repo, cfg=cfg)

    result = await retriever.retrieve("brake failure", None, Filters())

    vector_call, fts_call = repo.args("vector_search"), repo.args("fulltext_search")
    assert (vector_call["k"], fts_call["k"]) == (7, 9)
    assert (vector_call["strategy"], fts_call["strategy"]) == ("alt-v2", "alt-v2")
    assert vector_call["model"] == "other-model"
    assert (vector_call["ef_search"], vector_call["max_scan_tuples"]) == (77, 5000)
    assert fts_call["match_any"] is False
    assert len(result) == 3  # rerank_candidates
    # rrf_k = 10: rank 1 in one list is 1/11
    assert result[0].score == pytest.approx(1 / 11)


async def test_FR_RET_02_default_settings_are_50_50_60_30() -> None:
    cfg = RetrievalSettings()
    assert (cfg.mode, cfg.k_vector, cfg.k_fts, cfg.rrf_k, cfg.rerank_candidates) == ("hybrid", 50, 50, 60, 30)


async def test_FR_RET_02_settings_provider_is_used_when_no_cfg_is_given() -> None:
    repo = FakeRepo(vector_hits=[chunk(1, "vector")], fts_hits=[chunk(2, "fts")])
    retriever, _ = make_retriever(repo, cfg=RetrievalSettings(mode="fts"))

    await retriever.retrieve("brake failure", None, Filters())  # no cfg argument
    assert "vector_search" not in repo.names()

    await retriever.retrieve("brake failure", None, Filters(), RetrievalSettings(mode="vector"))
    assert "vector_search" in repo.names()  # an explicit cfg wins


async def test_FR_LANG_03_fulltext_uses_english_translation_and_vector_uses_original() -> None:
    repo = FakeRepo()
    retriever, embedder = make_retriever(repo)

    await retriever.retrieve("Bremsausfall beim F-150", "brake failure on the F-150", Filters())
    assert embedder.texts == [["Bremsausfall beim F-150"]]
    assert repo.args("fulltext_search")["q_en"] == "brake failure on the F-150"

    repo2 = FakeRepo()
    retriever2, _ = make_retriever(repo2)
    await retriever2.retrieve("brake failure", None, Filters())
    assert repo2.args("fulltext_search")["q_en"] == "brake failure"  # no translation: use the question


async def test_FR_RET_02_blank_question_returns_nothing_without_searching() -> None:
    repo = FakeRepo(vector_hits=[chunk(1, "vector")])
    retriever, embedder = make_retriever(repo)

    assert await retriever.retrieve("   \n", None, Filters()) == []
    assert repo.calls == []
    assert embedder.texts == []


async def test_FR_RET_02_whitespace_english_query_falls_back_to_question() -> None:
    repo = FakeRepo()
    retriever, _ = make_retriever(repo)

    await retriever.retrieve("brake failure", "   ", Filters())

    assert repo.args("fulltext_search")["q_en"] == "brake failure"


async def test_FR_RET_02_embedder_returning_wrong_count_is_a_retrieval_error() -> None:
    repo = FakeRepo()
    retriever, _ = make_retriever(repo, embedder=FakeEmbedder(vectors=[]))

    with pytest.raises(RetrievalError):
        await retriever.retrieve("brake failure", None, Filters())


async def test_FR_RET_02_database_error_in_a_search_propagates_as_retrieval_error() -> None:
    class BrokenRepo(FakeRepo):
        def fulltext_search(
            self, q_en: str, filters: Filters, k: int, strategy: str, match_any: bool
        ) -> list[ScoredChunk]:
            raise RetrievalError("fulltext_search failed (OperationalError)")

    retriever, _ = make_retriever(BrokenRepo())

    with pytest.raises(RetrievalError):
        await retriever.retrieve("brake failure", None, Filters())
