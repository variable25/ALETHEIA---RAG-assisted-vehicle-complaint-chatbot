"""Unit tests for BgeM3Embedder with fake models: no torch, no network, no GPU."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from aletheia_model import BgeM3Embedder, EmbeddingError, EmbeddingProvider, LocalModelUnavailableError
from aletheia_model import _local as local


class FakeEncoder:
    """Returns a 1024-dim vector per text whose first value is the number in the text ("t7" -> 7.0)."""

    def __init__(self, fail_with: Exception | None = None, dim: int = 1024) -> None:
        self.calls: list[list[str]] = []
        self.batch_sizes: list[int] = []
        self.kwargs: list[dict[str, object]] = []
        self.fail_with = fail_with
        self.dim = dim

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> list[list[float]]:
        if self.fail_with is not None:
            raise self.fail_with
        self.calls.append(list(sentences))
        self.batch_sizes.append(batch_size)
        self.kwargs.append({"normalize": normalize_embeddings, "progress": show_progress_bar})
        return [[float(s[1:])] + [0.0] * (self.dim - 1) for s in sentences]


class OutOfMemoryError(RuntimeError):
    """Same class name as torch.cuda.OutOfMemoryError."""


def texts(n: int) -> list[str]:
    return [f"t{i}" for i in range(n)]


def test_SRS_6_4_bge_m3_is_an_embedding_provider() -> None:
    provider: EmbeddingProvider = BgeM3Embedder(device="cpu", model=FakeEncoder())
    assert provider.model_id == "bge-m3"
    assert BgeM3Embedder.dimension == 1024


def test_SRS_6_4_bge_m3_batches_preserve_order() -> None:
    fake = FakeEncoder()
    vectors = BgeM3Embedder(device="cpu", batch_size=4, model=fake).embed(texts(10))
    assert [v[0] for v in vectors] == [float(i) for i in range(10)]
    assert all(len(v) == 1024 for v in vectors)
    assert fake.kwargs[0] == {"normalize": True, "progress": False}


def test_FR_ING_07_embed_in_batches() -> None:
    fake = FakeEncoder()
    BgeM3Embedder(device="cpu", batch_size=4, model=fake).embed(texts(10))
    assert [len(c) for c in fake.calls] == [4, 4, 2]
    assert fake.batch_sizes == [4, 4, 4]


def test_FR_ING_07_embed_empty_list_returns_empty_without_loading() -> None:
    fake = FakeEncoder()
    assert BgeM3Embedder(device="cpu", model=fake).embed([]) == []
    assert fake.calls == []


def test_D_12_device_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_DEVICE", "cpu")
    assert BgeM3Embedder(model=FakeEncoder()).device == "cpu"
    monkeypatch.setenv("EMBEDDING_DEVICE", "CUDA")
    assert BgeM3Embedder(model=FakeEncoder()).device == "cuda"


@pytest.mark.parametrize("env_value", ["", "   "])
@pytest.mark.parametrize(("cuda", "expected"), [(True, "cuda"), (False, "cpu")])
def test_D_12_empty_env_device_falls_back_to_auto(
    monkeypatch: pytest.MonkeyPatch, env_value: str, cuda: bool, expected: str
) -> None:
    monkeypatch.setenv("EMBEDDING_DEVICE", env_value)
    monkeypatch.setattr(local, "cuda_available", lambda: cuda)
    assert BgeM3Embedder(model=FakeEncoder()).device == expected


def test_D_12_explicit_device_beats_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_DEVICE", "cuda")
    assert BgeM3Embedder(device="cpu", model=FakeEncoder()).device == "cpu"


@pytest.mark.parametrize(("cuda", "expected"), [(True, "cuda"), (False, "cpu")])
def test_D_12_auto_device_picks_cuda_when_available(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, expected: str
) -> None:
    monkeypatch.delenv("EMBEDDING_DEVICE", raising=False)
    monkeypatch.setattr(local, "cuda_available", lambda: cuda)
    assert BgeM3Embedder(model=FakeEncoder()).device == expected
    assert BgeM3Embedder(device="auto", model=FakeEncoder()).device == expected


def test_D_12_unsupported_device_is_rejected() -> None:
    with pytest.raises(LocalModelUnavailableError, match="Unsupported device"):
        _ = BgeM3Embedder(device="tpu", model=FakeEncoder()).device


@pytest.mark.parametrize(
    ("device", "expected_batch", "expected_fp16"),
    [("cuda", 32, True), ("cpu", 8, False)],
)
def test_D_12_defaults_depend_on_device(device: str, expected_batch: int, expected_fp16: bool) -> None:
    emb = BgeM3Embedder(device=device, model=FakeEncoder())
    assert emb.batch_size == expected_batch
    assert emb.use_fp16 is expected_fp16
    assert emb.max_length == 512


def test_D_12_fp16_is_ignored_on_cpu_and_configurable_on_cuda() -> None:
    assert BgeM3Embedder(device="cpu", use_fp16=True, model=FakeEncoder()).use_fp16 is False
    assert BgeM3Embedder(device="cuda", use_fp16=False, model=FakeEncoder()).use_fp16 is False


@pytest.mark.parametrize("kwargs", [{"batch_size": 0}, {"max_length": 0}])
def test_SRS_6_4_bge_m3_rejects_invalid_sizes(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        BgeM3Embedder(device="cpu", **kwargs)


def test_SRS_6_4_bge_m3_cuda_oom_maps_to_clear_error() -> None:
    fake = FakeEncoder(fail_with=OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    emb = BgeM3Embedder(device="cpu", batch_size=64, model=fake)
    with pytest.raises(EmbeddingError) as info:
        emb.embed(texts(3))
    assert info.value.out_of_memory is True
    assert "batch_size=64" in str(info.value)
    assert "smaller batch_size" in str(info.value)
    assert "Traceback" not in str(info.value)


def test_SRS_6_4_bge_m3_other_failures_do_not_leak_details() -> None:
    fake = FakeEncoder(fail_with=ValueError("secret internal detail"))
    with pytest.raises(EmbeddingError) as info:
        BgeM3Embedder(device="cpu", model=fake).embed(texts(1))
    assert info.value.out_of_memory is False
    assert "secret" not in str(info.value)
    assert "ValueError" in str(info.value)


def test_SRS_6_4_bge_m3_wrong_dimension_is_an_error() -> None:
    with pytest.raises(EmbeddingError, match="unexpected shape"):
        BgeM3Embedder(device="cpu", model=FakeEncoder(dim=8)).embed(texts(2))


def test_SRS_6_4_bge_m3_accepts_numpy_like_output() -> None:
    class ArrayLike:
        def __init__(self, rows: list[list[float]]) -> None:
            self._rows = rows

        def tolist(self) -> list[list[float]]:
            return self._rows

    class NumpyEncoder(FakeEncoder):
        def encode(self, sentences: list[str], **kwargs: object) -> ArrayLike:  # type: ignore[override]
            return ArrayLike([[1.0] * 1024 for _ in sentences])

    assert len(BgeM3Embedder(device="cpu", model=NumpyEncoder()).embed(texts(2))) == 2  # type: ignore[arg-type]


# -- lazy loading of the optional extra --------------------------------------------------------


def test_SRS_6_4_import_does_not_import_torch() -> None:
    code = (
        "import sys, aletheia_model;"
        "bad = [m for m in ('torch', 'sentence_transformers') if m in sys.modules];"
        "print(','.join(bad))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "", f"imported eagerly: {result.stdout}"


def test_SRS_6_4_bge_m3_missing_extra_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # makes the import raise ImportError
    with pytest.raises(LocalModelUnavailableError, match="local extra"):
        BgeM3Embedder(device="cpu").embed(["t1"])


def test_SRS_6_4_bge_m3_loads_lazily_once_with_configured_options(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[tuple[str, str]] = []
    halved: list[bool] = []

    class FakeSentenceTransformer(FakeEncoder):
        max_seq_length = 0

        def __init__(self, repo: str, device: str) -> None:
            super().__init__()
            created.append((repo, device))

        def half(self) -> None:
            halved.append(True)

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    emb = BgeM3Embedder(device="cuda", max_length=256)
    assert created == []  # nothing loads in the constructor
    emb.embed(["t1"])
    emb.embed(["t2"])
    assert created == [("BAAI/bge-m3", "cuda")]
    assert halved == [True]
    assert emb._model is not None
    assert emb._model.max_seq_length == 256  # type: ignore[attr-defined]


def test_SRS_6_4_bge_m3_cpu_load_skips_fp16(monkeypatch: pytest.MonkeyPatch) -> None:
    halved: list[bool] = []

    class FakeSentenceTransformer(FakeEncoder):
        max_seq_length = 0

        def __init__(self, repo: str, device: str) -> None:
            super().__init__()

        def half(self) -> None:
            halved.append(True)

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    BgeM3Embedder(device="cpu").embed(["t1"])
    assert halved == []


@pytest.mark.parametrize(
    ("error", "is_oom"),
    [(OutOfMemoryError("CUDA out of memory"), True), (OSError("repository not found"), False)],
)
def test_SRS_6_4_bge_m3_load_failures_are_mapped(
    monkeypatch: pytest.MonkeyPatch, error: Exception, is_oom: bool
) -> None:
    def broken(repo: str, device: str) -> None:
        raise error

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = broken  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    expected = EmbeddingError if is_oom else LocalModelUnavailableError
    with pytest.raises(expected) as info:
        BgeM3Embedder(device="cuda").embed(["t1"])
    assert "repository" not in str(info.value)


def test_D_12_cuda_available_is_false_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    assert local.cuda_available() is False


def test_D_12_cuda_available_asks_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert local.cuda_available() is True


def test_SRS_6_4_bge_m3_inference_is_serialised_across_threads() -> None:
    class Probe(FakeEncoder):
        def __init__(self) -> None:
            super().__init__()
            self.active = 0
            self.max_active = 0
            self.guard = threading.Lock()

        def encode(self, sentences: list[str], **kwargs: Any) -> list[list[float]]:
            with self.guard:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.01)
            with self.guard:
                self.active -= 1
            return [[float(s[1:])] + [0.0] * 1023 for s in sentences]

    probe = Probe()
    emb = BgeM3Embedder(device="cpu", batch_size=2, model=probe)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda n: emb.embed(texts(6)), range(8)))
    assert probe.max_active == 1
    assert all([v[0] for v in r] == [float(i) for i in range(6)] for r in results)


@pytest.mark.parametrize(
    "message",
    [
        "CUDA out of memory",
        "[enforce fail] DefaultCPUAllocator: not enough memory",
        "can't allocate memory: you tried",
    ],
)
def test_SRS_6_4_oom_detector_recognises_cpu_and_cuda_messages(message: str) -> None:
    assert local.is_out_of_memory(RuntimeError(message)) is True
    assert local.is_out_of_memory(RuntimeError("something else broke")) is False
    assert local.is_out_of_memory(OutOfMemoryError("")) is True
