"""Unit tests for BgeReranker with fake models: no torch, no network, no GPU."""

from __future__ import annotations

import math
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest
from aletheia_model import BgeReranker, LocalModelUnavailableError, Reranker, RerankError
from aletheia_model.reranking.bge_reranker import sigmoid


class FakeScorer:
    """Returns the number found in each doc ("d3" -> 3.0) as a raw logit."""

    def __init__(self, fail_with: Exception | None = None, offset: float = 0.0) -> None:
        self.calls: list[tuple[list[tuple[str, str]], int]] = []
        self.fail_with = fail_with
        self.offset = offset

    def predict(self, pairs: list[tuple[str, str]], *, batch_size: int) -> list[float]:
        if self.fail_with is not None:
            raise self.fail_with
        self.calls.append((pairs, batch_size))
        return [float(doc[1:]) + self.offset for _, doc in pairs]


class OutOfMemoryError(RuntimeError):
    """Same class name as torch.cuda.OutOfMemoryError."""


def test_SRS_6_4_reranker_is_a_reranker() -> None:
    reranker: Reranker = BgeReranker(device="cpu", model=FakeScorer())
    assert reranker.model_id == "bge-reranker-v2-m3"


def test_SRS_6_4_reranker_sorted_descending_with_original_indices() -> None:
    result = BgeReranker(device="cpu", model=FakeScorer()).rerank("q", ["d1", "d5", "d-3", "d2"], top_n=4)
    assert [i for i, _ in result] == [1, 3, 0, 2]
    scores = [s for _, s in result]
    assert scores == sorted(scores, reverse=True)


def test_SRS_6_4_reranker_top_n_is_clipped() -> None:
    reranker = BgeReranker(device="cpu", model=FakeScorer())
    docs = ["d1", "d2", "d3"]
    assert [i for i, _ in reranker.rerank("q", docs, top_n=2)] == [2, 1]
    assert len(reranker.rerank("q", docs, top_n=10)) == 3
    assert reranker.rerank("q", docs, top_n=0) == []
    assert reranker.rerank("q", docs, top_n=-1) == []


def test_SRS_6_4_reranker_empty_docs_returns_empty_without_loading() -> None:
    fake = FakeScorer()
    assert BgeReranker(device="cpu", model=fake).rerank("q", [], top_n=6) == []
    assert fake.calls == []


def test_SRS_6_4_reranker_scores_are_sigmoid_in_0_1() -> None:
    result = BgeReranker(device="cpu", model=FakeScorer()).rerank("q", ["d0", "d2", "d-800", "d800"], top_n=4)
    by_index = dict(result)
    assert by_index[0] == pytest.approx(0.5)
    assert by_index[1] == pytest.approx(1 / (1 + math.exp(-2)))
    assert by_index[2] == pytest.approx(0.0, abs=1e-12)
    assert by_index[3] == pytest.approx(1.0)
    assert all(0.0 <= s <= 1.0 for s in by_index.values())


def test_SRS_6_4_sigmoid_is_stable_for_extreme_logits() -> None:
    assert sigmoid(-1e6) == 0.0
    assert sigmoid(1e6) == 1.0


def test_SRS_6_4_reranker_ties_keep_original_order() -> None:
    result = BgeReranker(device="cpu", model=FakeScorer()).rerank("q", ["d1", "d1", "d1"], top_n=3)
    assert [i for i, _ in result] == [0, 1, 2]


def test_SRS_6_4_reranker_pairs_query_with_each_doc_and_batches() -> None:
    fake = FakeScorer()
    BgeReranker(device="cpu", batch_size=5, model=fake).rerank("brake recall", ["d1", "d2"], top_n=2)
    pairs, batch_size = fake.calls[0]
    assert pairs == [("brake recall", "d1"), ("brake recall", "d2")]
    assert batch_size == 5


def test_D_12_reranker_device_and_batch_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_DEVICE", "cpu")
    cpu = BgeReranker(model=FakeScorer())
    assert (cpu.device, cpu.batch_size, cpu.max_length) == ("cpu", 8, 512)
    assert BgeReranker(device="cuda", model=FakeScorer()).batch_size == 32


@pytest.mark.parametrize("kwargs", [{"batch_size": 0}, {"max_length": 0}])
def test_SRS_6_4_reranker_rejects_invalid_sizes(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        BgeReranker(device="cpu", **kwargs)


def test_NFR_AVL_02_reranker_failure_raises_rerank_error() -> None:
    fake = FakeScorer(fail_with=RuntimeError("secret internal detail"))
    with pytest.raises(RerankError) as info:
        BgeReranker(device="cpu", model=fake).rerank("q", ["d1"], top_n=1)
    assert info.value.out_of_memory is False
    assert "secret" not in str(info.value)


def test_NFR_AVL_02_reranker_oom_maps_to_clear_error() -> None:
    fake = FakeScorer(fail_with=OutOfMemoryError("CUDA out of memory"))
    with pytest.raises(RerankError, match="smaller batch_size") as info:
        BgeReranker(device="cpu", batch_size=64, model=fake).rerank("q", ["d1"], top_n=1)
    assert info.value.out_of_memory is True


def test_NFR_AVL_02_reranker_wrong_score_count_is_an_error() -> None:
    class Short(FakeScorer):
        def predict(self, pairs: list[tuple[str, str]], *, batch_size: int) -> list[float]:
            return [0.1]

    with pytest.raises(RerankError, match="scores"):
        BgeReranker(device="cpu", model=Short()).rerank("q", ["d1", "d2"], top_n=2)


def test_SRS_6_4_reranker_accepts_numpy_like_output() -> None:
    class ArrayLike:
        def tolist(self) -> list[float]:
            return [1.0, 3.0]

    class NumpyScorer(FakeScorer):
        def predict(self, pairs: list[tuple[str, str]], *, batch_size: int) -> ArrayLike:  # type: ignore[override]
            return ArrayLike()

    result = BgeReranker(device="cpu", model=NumpyScorer()).rerank("q", ["a", "b"], top_n=2)
    assert [i for i, _ in result] == [1, 0]


# -- lazy loading of the optional extra --------------------------------------------------------


def test_SRS_6_4_reranker_missing_extra_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(LocalModelUnavailableError, match="local extra"):
        BgeReranker(device="cpu").rerank("q", ["d1"], top_n=1)


def test_SRS_6_4_reranker_loads_lazily_once_and_returns_raw_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[tuple[str, str, int]] = []
    predict_kwargs: list[dict[str, object]] = []

    class FakeCrossEncoder:
        def __init__(self, repo: str, device: str, max_length: int) -> None:
            created.append((repo, device, max_length))

        def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
            predict_kwargs.append(kwargs)
            return [0.0 for _ in pairs]

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    reranker = BgeReranker(device="cpu", max_length=128)
    assert created == []
    assert reranker.rerank("q", ["a"], top_n=1) == [(0, 0.5)]
    reranker.rerank("q", ["a"], top_n=1)
    assert created == [("BAAI/bge-reranker-v2-m3", "cpu", 128)]
    assert predict_kwargs[0]["batch_size"] == 8
    assert predict_kwargs[0]["show_progress_bar"] is False


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (OutOfMemoryError("CUDA out of memory"), RerankError),
        (OSError("repo missing"), LocalModelUnavailableError),
    ],
)
def test_SRS_6_4_reranker_load_failures_are_mapped(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: type[Exception]
) -> None:
    def broken(repo: str, device: str, max_length: int, **options: object) -> None:
        raise error

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = broken  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    with pytest.raises(expected):
        BgeReranker(device="cuda").rerank("q", ["d1"], top_n=1)


def test_SRS_6_4_reranker_inference_is_serialised_across_threads() -> None:
    class Probe(FakeScorer):
        def __init__(self) -> None:
            super().__init__()
            self.active = 0
            self.max_active = 0
            self.guard = threading.Lock()

        def predict(self, pairs: list[tuple[str, str]], *, batch_size: int) -> list[float]:
            with self.guard:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.01)
            with self.guard:
                self.active -= 1
            return [float(doc[1:]) for _, doc in pairs]

    probe = Probe()
    reranker = BgeReranker(device="cpu", model=probe)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda n: reranker.rerank("q", ["d1", "d3", "d2"], top_n=3), range(8)))
    assert probe.max_active == 1
    assert all([i for i, _ in r] == [1, 2, 0] for r in results)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_NFR_AVL_02_reranker_non_finite_score_raises_rerank_error(bad: float) -> None:
    class Bad(FakeScorer):
        def predict(self, pairs: list[tuple[str, str]], *, batch_size: int) -> list[float]:
            return [1.0, bad]

    with pytest.raises(RerankError, match="non-finite"):
        BgeReranker(device="cpu", model=Bad()).rerank("q", ["a", "b"], top_n=2)


def test_SRS_6_4_reranker_uses_half_precision_on_a_gpu_and_float32_on_a_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options_seen: list[dict[str, object]] = []

    def factory(repo: str, device: str, max_length: int, **options: object) -> object:
        options_seen.append({"device": device, **options})

        class Encoder:
            def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
                return [0.0 for _ in pairs]

        return Encoder()

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    BgeReranker(device="cuda").rerank("q", ["d1"], top_n=1)
    BgeReranker(device="cpu").rerank("q", ["d1"], top_n=1)
    assert options_seen[0] == {"device": "cuda", "model_kwargs": {"torch_dtype": "float16"}}
    assert options_seen[1] == {"device": "cpu"}
