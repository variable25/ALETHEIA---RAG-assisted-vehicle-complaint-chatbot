"""Real-model tests: BGE-M3 and bge-reranker-v2-m3 on the device from EMBEDDING_DEVICE.

Run with ``pytest -m gpu``. The first run downloads about 4.5 GB of weights into HF_HOME.
CI runs ``-m "not gpu"``.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Iterator

import pytest
from aletheia_model import BgeM3Embedder, BgeReranker
from aletheia_model._local import cuda_available

pytestmark = pytest.mark.gpu

EN = "The brake pedal went soft and the car would not stop, so the manufacturer recalled it."
DE = (
    "Das Bremspedal wurde weich und das Auto liess sich nicht anhalten, daher rief der Hersteller es zurueck."
)
UNRELATED = "The bakery downtown sells fresh sourdough bread every Sunday morning."


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


@pytest.fixture(scope="module")
def device() -> str:
    return os.environ.get("EMBEDDING_DEVICE") or "auto"


@pytest.fixture(scope="module")
def embedder(device: str) -> Iterator[BgeM3Embedder]:
    yield BgeM3Embedder(device=device)


@pytest.fixture(scope="module")
def reranker(device: str) -> Iterator[BgeReranker]:
    yield BgeReranker(device=device)


def test_SRS_6_4_bge_m3_real_dimension_and_unit_norm(embedder: BgeM3Embedder) -> None:
    vectors = embedder.embed([EN, DE, UNRELATED])
    assert len(vectors) == 3
    for v in vectors:
        assert len(v) == 1024
        assert norm(v) == pytest.approx(1.0, abs=1e-3)


def test_NFR_QUAL_06_bge_m3_real_en_de_paraphrase_beats_unrelated(embedder: BgeM3Embedder) -> None:
    en, de, other = embedder.embed([EN, DE, UNRELATED])
    assert cosine(en, de) > cosine(en, other)
    assert cosine(en, de) > 0.6


def test_FR_ING_07_bge_m3_real_batch_matches_single(embedder: BgeM3Embedder) -> None:
    together = embedder.embed([EN, DE])
    single = embedder.embed([DE])[0]
    assert cosine(together[1], single) > 0.99


def test_D_12_bge_m3_real_gpu_and_cpu_vectors_agree(embedder: BgeM3Embedder) -> None:
    cpu = BgeM3Embedder(device="cpu")
    for gpu_vec, cpu_vec in zip(embedder.embed([EN, DE]), cpu.embed([EN, DE]), strict=True):
        assert cosine(gpu_vec, cpu_vec) > 0.99


def test_D_12_bge_m3_real_gpu_throughput(embedder: BgeM3Embedder, capsys: pytest.CaptureFixture[str]) -> None:
    if not cuda_available():
        pytest.skip("no CUDA GPU")
    batch = BgeM3Embedder(device="cuda", batch_size=32)
    texts = [
        f"{EN} Complaint number {i}: the {'front' if i % 2 else 'rear'} brakes failed." for i in range(200)
    ]
    batch.embed(texts[:32])  # warm-up, includes model load
    import torch

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    vectors = batch.embed(texts)
    seconds = time.perf_counter() - start
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    with capsys.disabled():
        print(
            f"\n[gpu] 200 texts in {seconds:.2f}s = {200 / seconds:.0f} texts/s, peak VRAM {peak_mib:.0f} MiB"
        )
    assert len(vectors) == 200


def test_SRS_6_4_reranker_real_relevant_doc_outranks_unrelated(reranker: BgeReranker) -> None:
    docs = [
        UNRELATED,
        "Recall 21V-123: the brake master cylinder may leak, causing brake failure and longer stops.",
        "The infotainment screen flickers when the radio is switched on.",
    ]
    result = reranker.rerank("brake failure recall", docs, top_n=3)
    assert result[0][0] == 1
    assert all(0.0 <= score <= 1.0 for _, score in result)
    assert result[0][1] > 0.5 > result[-1][1]


def test_FR_LANG_reranker_real_german_query_finds_english_doc(reranker: BgeReranker) -> None:
    docs = [UNRELATED, "Recall: the brake master cylinder may leak, causing brake failure."]
    result = reranker.rerank("Rueckruf wegen Bremsversagen", docs, top_n=1)
    assert result[0][0] == 1
