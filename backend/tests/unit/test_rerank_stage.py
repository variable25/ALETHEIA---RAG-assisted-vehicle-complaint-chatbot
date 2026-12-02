"""RerankStage: top 30 to 6, 2 s fallback, relevance threshold (FR-RET-03, FR-RET-04)."""

from __future__ import annotations

import asyncio
import logging
import math
import uuid
from pathlib import Path
from typing import Any

import pytest
import yaml
from aletheia_api.retrieval.models import ChunkSource, RetrievalSettings, ScoredChunk
from aletheia_api.retrieval.rerank import VEHICLES_SEPARATOR, RerankStage, create_reranker
from aletheia_model import BgeReranker, Scored
from pydantic import ValidationError


def chunk(n: int, source: ChunkSource = "fused", vector_score: float | None = None) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=uuid.UUID(int=n),
        record_id=f"recall:R{n}",
        score=1.0 / (60 + n),
        source=source,
        vector_score=vector_score,
        text=f"text {n}",
    )


def candidates(count: int = 30, vector_score: float | None = None) -> list[ScoredChunk]:
    return [chunk(n, vector_score=vector_score) for n in range(1, count + 1)]


class FakeReranker:
    """Scores by a function of the document index; records what it was asked."""

    def __init__(self, scores: dict[int, float] | None = None, default: float = 0.5) -> None:
        self.scores = scores or {}
        self.default = default
        self.calls: list[tuple[str, list[str], int]] = []

    async def arerank(self, query: str, docs: list[str], n: int) -> list[Scored]:
        self.calls.append((query, docs, n))
        scored = [(i, self.scores.get(i, self.default)) for i in range(len(docs))]
        scored.sort(key=lambda p: -p[1])  # stable: equal scores keep document order
        return scored[:n]


class FailingReranker:
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    async def arerank(self, query: str, docs: list[str], n: int) -> list[Scored]:
        self.calls += 1
        raise self.error


class StuckReranker:
    """Never answers until released (a slow model that cannot be cancelled)."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.calls = 0

    async def arerank(self, query: str, docs: list[str], n: int) -> list[Scored]:
        self.calls += 1
        await self.release.wait()
        return [(i, 0.9) for i in range(min(n, len(docs)))]


class BadReranker:
    def __init__(self, result: list[Scored]) -> None:
        self.result = result

    async def arerank(self, query: str, docs: list[str], n: int) -> list[Scored]:
        return self.result


def cfg(**kwargs: Any) -> RetrievalSettings:
    return RetrievalSettings(**kwargs)


# --- FR-RET-03: rerank top 30 to top 6 --------------------------------------------------------


async def test_FR_RET_03_reranks_30_candidates_down_to_6_in_reranker_order() -> None:
    # the reranker prefers the last candidates
    llm = FakeReranker({i: i / 100 for i in range(30)})
    result = await RerankStage(llm).run("brake failure", candidates(30), cfg(relevance_threshold=0.1))

    assert [c.chunk_id.int for c in result.chunks] == [30, 29, 28, 27, 26, 25]
    assert result.chunks[0].rerank_score == pytest.approx(0.29)
    assert result.reranked is True
    assert result.rerank_fallback is False
    assert result.refuse is False
    assert result.score_kind == "rerank"
    assert result.best_score == pytest.approx(0.29)


async def test_FR_RET_03_question_and_chunk_texts_go_to_the_reranker() -> None:
    llm = FakeReranker()
    await RerankStage(llm).run("why does it stall?", candidates(4), cfg())

    query, docs, n = llm.calls[0]
    assert query == "why does it stall?"
    assert docs == ["text 1", "text 2", "text 3", "text 4"]
    assert n == 4  # every candidate is scored, so the best score is known


@pytest.mark.parametrize("top_n", [3, 6, 10])
async def test_FR_RET_03_top_n_comes_from_config(top_n: int) -> None:
    result = await RerankStage(FakeReranker()).run("q", candidates(30), cfg(rerank_top_n=top_n))
    assert len(result.chunks) == top_n


@pytest.mark.parametrize("top_n", [2, 11])
def test_FR_RET_03_top_n_must_be_between_3_and_10(top_n: int) -> None:
    with pytest.raises(ValidationError):
        cfg(rerank_top_n=top_n)


def test_FR_RET_03_top_n_must_not_exceed_the_candidates() -> None:
    with pytest.raises(ValidationError):
        cfg(rerank_top_n=8, rerank_candidates=5)


async def test_FR_RET_03_fewer_candidates_than_top_n_returns_them_all() -> None:
    result = await RerankStage(FakeReranker()).run("q", candidates(2), cfg())
    assert len(result.chunks) == 2


async def test_FR_RET_03_reranker_off_uses_fused_order_without_calling_it() -> None:
    llm = FakeReranker()
    result = await RerankStage(llm).run("q", candidates(30, vector_score=0.8), cfg(reranker_on=False))

    assert llm.calls == []
    assert [c.chunk_id.int for c in result.chunks] == [1, 2, 3, 4, 5, 6]
    assert result.reranked is False
    assert result.rerank_fallback is False  # switched off is not a fallback
    assert result.fallback_reason is None
    assert all(c.rerank_score is None for c in result.chunks)


# --- FR-RET-03 AC 2: fallback ------------------------------------------------------------------


async def test_FR_RET_03_reranker_error_falls_back_to_fused_order_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = FailingReranker(RuntimeError("CUDA out of memory"))
    with caplog.at_level(logging.WARNING, logger="aletheia_api.retrieval.rerank"):
        result = await RerankStage(llm).run("q", candidates(30, vector_score=0.8), cfg())

    assert [c.chunk_id.int for c in result.chunks] == [1, 2, 3, 4, 5, 6]
    assert result.rerank_fallback is True
    assert result.fallback_reason == "error"
    assert result.reranked is False
    assert result.refuse is False
    fallbacks = [r for r in caplog.records if r.getMessage() == "rerank_fallback"]
    assert len(fallbacks) == 1
    assert fallbacks[0].reason == "error"  # type: ignore[attr-defined]
    # the exception text (which can name devices or paths) is not logged, only its class
    assert "CUDA" not in caplog.text


async def test_FR_RET_03_reranker_not_configured_is_a_fallback_too() -> None:
    from aletheia_model import ProviderNotConfiguredError

    llm = FailingReranker(ProviderNotConfiguredError("no reranker is configured"))
    result = await RerankStage(llm).run("q", candidates(10, vector_score=0.8), cfg())
    assert result.rerank_fallback is True
    assert len(result.chunks) == 6


async def test_FR_RET_03_reranker_slower_than_the_limit_falls_back() -> None:
    llm = StuckReranker()
    stage = RerankStage(llm)
    started = asyncio.get_running_loop().time()
    result = await stage.run("q", candidates(30, vector_score=0.8), cfg(rerank_timeout_s=0.05))
    elapsed = asyncio.get_running_loop().time() - started
    llm.release.set()
    await asyncio.sleep(0)

    assert result.rerank_fallback is True
    assert result.fallback_reason == "timeout"
    assert [c.chunk_id.int for c in result.chunks] == [1, 2, 3, 4, 5, 6]
    assert elapsed < 1.0


async def test_FR_RET_03_default_time_limit_is_two_seconds() -> None:
    assert cfg().rerank_timeout_s == 2.0


async def test_FR_RET_03_piled_up_calls_fall_back_immediately_until_they_finish() -> None:
    llm = StuckReranker()
    stage = RerankStage(llm, max_inflight=2)
    quick = cfg(rerank_timeout_s=0.02)
    pool = candidates(10, vector_score=0.8)

    first = await stage.run("q", pool, quick)
    second = await stage.run("q", pool, quick)
    third = await stage.run("q", pool, quick)

    assert [first.fallback_reason, second.fallback_reason, third.fallback_reason] == [
        "timeout",
        "timeout",
        "busy",
    ]
    assert llm.calls == 2  # the third call never reached the model

    llm.release.set()  # let the stuck calls end
    await asyncio.sleep(0.05)


async def test_FR_RET_03_reranking_works_again_after_stuck_calls_finish() -> None:
    llm = StuckReranker()
    stage = RerankStage(llm, max_inflight=1)
    pool = candidates(10, vector_score=0.8)

    stuck = await stage.run("q", pool, cfg(rerank_timeout_s=0.02))
    busy = await stage.run("q", pool, cfg(rerank_timeout_s=0.02))
    assert (stuck.fallback_reason, busy.fallback_reason) == ("timeout", "busy")

    llm.release.set()
    await asyncio.sleep(0.05)  # the late call ends and frees its slot
    recovered = await stage.run("q", pool, cfg(rerank_timeout_s=1.0))
    assert recovered.reranked is True
    assert recovered.rerank_fallback is False


async def test_FR_RET_03_late_failure_of_a_timed_out_call_is_swallowed() -> None:
    class SlowFailing:
        async def arerank(self, query: str, docs: list[str], n: int) -> list[Scored]:
            await asyncio.sleep(0.05)
            raise RuntimeError("late")

    stage = RerankStage(SlowFailing(), max_inflight=1)
    result = await stage.run("q", candidates(10, vector_score=0.8), cfg(rerank_timeout_s=0.01))
    assert result.fallback_reason == "timeout"
    await asyncio.sleep(0.1)  # no "exception was never retrieved" and the slot is free again
    assert stage._inflight == 0  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [(0, 0.9), (0, 0.8)],  # duplicate index
        [(99, 0.9)],  # out of range
        [(-1, 0.9)],
        [(0, math.nan)],
        [(0, math.inf)],
    ],
)
async def test_FR_RET_03_unusable_reranker_result_falls_back(bad: list[Scored]) -> None:
    result = await RerankStage(BadReranker(bad)).run("q", candidates(10, vector_score=0.8), cfg())
    assert result.fallback_reason == "invalid_result"
    assert [c.chunk_id.int for c in result.chunks] == [1, 2, 3, 4, 5, 6]


def test_FR_RET_03_max_inflight_must_be_positive() -> None:
    with pytest.raises(ValueError):
        RerankStage(FakeReranker(), max_inflight=0)


# --- FR-RET-04: relevance threshold ------------------------------------------------------------


async def test_FR_RET_04_best_reranker_score_below_threshold_refuses_without_chunks() -> None:
    llm = FakeReranker(default=0.04)
    result = await RerankStage(llm).run("q", candidates(10), cfg(relevance_threshold=0.05))

    assert result.refuse is True
    assert result.reason == "below_threshold"
    assert result.chunks == []  # nothing can reach the prompt
    assert result.best_score == pytest.approx(0.04)
    assert result.threshold == 0.05
    assert result.score_kind == "rerank"


async def test_FR_RET_04_score_equal_to_threshold_is_not_refused() -> None:
    result = await RerankStage(FakeReranker(default=0.05)).run(
        "q", candidates(10), cfg(relevance_threshold=0.05)
    )
    assert result.refuse is False
    assert result.reason is None


async def test_FR_RET_04_one_good_chunk_is_enough() -> None:
    llm = FakeReranker({3: 0.9}, default=0.01)
    result = await RerankStage(llm).run("q", candidates(10), cfg(relevance_threshold=0.5))
    assert result.refuse is False
    assert result.chunks[0].chunk_id.int == 4


async def test_FR_RET_04_no_candidates_refuses_without_calling_the_reranker() -> None:
    llm = FakeReranker()
    result = await RerankStage(llm).run("q", [], cfg())
    assert result.refuse is True
    assert result.reason == "no_candidates"
    assert result.chunks == []
    assert llm.calls == []


async def test_FR_RET_04_without_reranker_the_best_similarity_is_compared() -> None:
    low = candidates(10, vector_score=0.30)
    high = [*low[:-1], chunk(10, vector_score=0.55)]
    settings = cfg(reranker_on=False, similarity_threshold=0.40)

    refused = await RerankStage(FakeReranker()).run("q", low, settings)
    answered = await RerankStage(FakeReranker()).run("q", high, settings)

    assert refused.refuse is True
    assert refused.score_kind == "similarity"
    assert refused.best_score == pytest.approx(0.30)
    assert refused.chunks == []
    assert answered.refuse is False
    assert answered.best_score == pytest.approx(0.55)  # the best of all candidates, not only the top 6
    assert len(answered.chunks) == 6


async def test_FR_RET_04_after_a_fallback_the_similarity_threshold_applies_not_the_reranker_one() -> None:
    # relevance_threshold 0.9 is on the reranker scale and must not be applied to cosine similarity
    settings = cfg(relevance_threshold=0.9, similarity_threshold=0.40)
    result = await RerankStage(FailingReranker(RuntimeError("x"))).run(
        "q", candidates(10, vector_score=0.6), settings
    )
    assert result.rerank_fallback is True
    assert result.refuse is False
    assert result.score_kind == "similarity"
    assert result.threshold == 0.40


async def test_FR_RET_04_full_text_only_candidates_have_no_similarity_so_no_threshold_refusal() -> None:
    fts_only = [chunk(n) for n in range(1, 8)]  # vector_score is None
    result = await RerankStage(FakeReranker()).run(
        "q", fts_only, cfg(reranker_on=False, similarity_threshold=0.9)
    )
    assert result.refuse is False
    assert result.score_kind == "none"
    assert result.best_score is None
    assert result.threshold is None
    assert len(result.chunks) == 6


# --- FR-RET-02 AC 1 with reranking: the campaign match stays first ------------------------------


async def test_FR_RET_02_exact_campaign_chunk_stays_first_whatever_the_reranker_says() -> None:
    pool = [chunk(1, "exact"), *[chunk(n) for n in range(2, 12)]]
    llm = FakeReranker({0: 0.001, 7: 0.9}, default=0.2)  # the bare number scores low
    result = await RerankStage(llm).run("recall 23V456000", pool, cfg(relevance_threshold=0.1))

    assert result.chunks[0].chunk_id.int == 1
    assert result.chunks[0].rerank_score == pytest.approx(0.001)
    assert result.chunks[1].chunk_id.int == 8  # then the reranker's best
    assert len(result.chunks) == 6


async def test_FR_RET_02_exact_campaign_match_is_not_refused_by_the_threshold() -> None:
    pool = [chunk(1, "exact"), chunk(2)]
    result = await RerankStage(FakeReranker(default=0.001)).run(
        "recall 23V456000", pool, cfg(relevance_threshold=0.5)
    )
    assert result.refuse is False
    assert result.chunks[0].chunk_id.int == 1


async def test_FR_RET_02_exact_match_is_first_without_the_reranker_too() -> None:
    pool = [chunk(1, "exact", vector_score=None), chunk(2, vector_score=0.1)]
    result = await RerankStage(FakeReranker()).run(
        "recall 23V456000", pool, cfg(reranker_on=False, similarity_threshold=0.9)
    )
    assert result.refuse is False
    assert result.chunks[0].chunk_id.int == 1


async def test_FR_RET_03_stage_does_not_change_its_inputs() -> None:
    pool = candidates(10)
    before = list(pool)
    await RerankStage(FakeReranker({9: 0.9})).run("q", pool, cfg())
    assert pool == before
    assert all(c.rerank_score is None for c in pool)


# --- config: switch, device and the YAML files --------------------------------------------------


def test_FR_RET_03_create_reranker_is_none_when_switched_off() -> None:
    assert create_reranker(cfg(reranker_on=False)) is None


def test_FR_RET_03_create_reranker_uses_the_configured_device() -> None:
    reranker = create_reranker(cfg(reranker_on=True, reranker_device="cpu"))
    assert isinstance(reranker, BgeReranker)
    assert reranker.device == "cpu"  # nothing is loaded until the first call


def test_FR_RET_03_device_must_be_auto_cpu_or_cuda() -> None:
    with pytest.raises(ValidationError):
        cfg(reranker_device="tpu")


CONFIG_DIR = Path(__file__).resolve().parents[3] / "model" / "configs"


def load_config(name: str) -> dict[str, Any]:
    data = yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_FR_ADM_03_default_config_file_has_the_reranker_on_with_a_device_and_threshold() -> None:
    data = load_config("hybrid-rerank.v1.yaml")
    settings = RetrievalSettings.model_validate(data)

    assert (data["name"], data["version"]) == ("hybrid-rerank", 1)
    assert settings.reranker_on is True
    assert settings.reranker_device == "auto"
    assert settings.mode == "hybrid"
    assert (settings.k_vector, settings.k_fts, settings.rrf_k) == (50, 50, 60)
    assert (settings.rerank_candidates, settings.rerank_top_n, settings.rerank_timeout_s) == (30, 6, 2.0)
    assert 0 < settings.relevance_threshold < 1
    assert 0 < settings.similarity_threshold < 1


def test_FR_ADM_03_no_reranker_config_file_switches_it_off() -> None:
    settings = RetrievalSettings.model_validate(load_config("hybrid.v1.yaml"))
    assert settings.reranker_on is False
    assert settings.similarity_threshold > 0


def test_FR_ADM_03_active_config_default_names_an_existing_file() -> None:
    from aletheia_api.platform.settings import Settings

    default = Settings.model_fields["active_config"].default
    assert (CONFIG_DIR / f"{default}.yaml").is_file()


def test_FR_RET_02_config_key_retrieval_mode_and_the_short_name_both_work() -> None:
    assert RetrievalSettings.model_validate({"retrieval_mode": "fts"}).mode == "fts"
    assert RetrievalSettings.model_validate({"mode": "vector"}).mode == "vector"
    assert RetrievalSettings.model_validate({"generation_model": "ignored-here"}).mode == "hybrid"


# --- the reranker reads the full vehicle list of recalls (config rerank_vehicle_list) ------------


def _lines(ids: list[str]) -> dict[str, str]:
    return {i: f"LIST-{i}" for i in ids if i != "recall:R2"}


async def test_FR_RET_03_vehicle_list_is_added_to_recall_texts_when_the_config_says_so() -> None:
    fake = FakeReranker()
    stage = RerankStage(fake, vehicle_lines=_lines)  # type: ignore[arg-type]
    await stage.run("q", candidates(3), cfg(rerank_vehicle_list=True))
    docs = fake.calls[0][1]
    assert docs[0] == "text 1" + VEHICLES_SEPARATOR + "LIST-recall:R1"
    assert docs[1] == "text 2"  # no list known for this record: text unchanged
    assert docs[2].endswith("LIST-recall:R3")


async def test_FR_RET_03_vehicle_list_is_not_used_when_the_config_is_off() -> None:
    fake = FakeReranker()
    stage = RerankStage(fake, vehicle_lines=_lines)  # type: ignore[arg-type]
    await stage.run("q", candidates(3), cfg())
    assert fake.calls[0][1] == ["text 1", "text 2", "text 3"]


async def test_FR_RET_03_a_failing_vehicle_lookup_does_not_break_reranking() -> None:
    def broken(ids: list[str]) -> dict[str, str]:
        raise RuntimeError("db down")

    fake = FakeReranker()
    stage = RerankStage(fake, vehicle_lines=broken)  # type: ignore[arg-type]
    result = await stage.run("q", candidates(3), cfg(rerank_vehicle_list=True))
    assert result.reranked is True
    assert fake.calls[0][1] == ["text 1", "text 2", "text 3"]


def test_FR_RET_03_answer_sources_defaults_to_all_and_stays_within_1_to_10() -> None:
    assert RetrievalSettings().answer_sources is None
    assert RetrievalSettings(answer_sources=4).answer_sources == 4
    with pytest.raises(ValidationError):
        RetrievalSettings(answer_sources=0)
