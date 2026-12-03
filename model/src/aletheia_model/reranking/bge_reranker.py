"""bge-reranker-v2-m3 cross-encoder reranker. Implements ``Reranker`` (SRS §6.4, FR-RET).

``torch`` and ``sentence_transformers`` come from the optional ``local`` extra and are imported only
when the model is first used, so importing ``aletheia_model`` never needs them.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Sequence
from typing import Final, Protocol, cast

from aletheia_model._local import (
    import_local_module,
    is_cuda,
    is_out_of_memory,
    release_gpu_memory,
    resolve_device,
)
from aletheia_model.errors import LocalModelUnavailableError, RerankError
from aletheia_model.types import Scored

logger = logging.getLogger(__name__)

HF_REPO: Final = "BAAI/bge-reranker-v2-m3"
DEFAULT_MAX_LENGTH: Final = 512
GPU_BATCH_SIZE: Final = 32
CPU_BATCH_SIZE: Final = 8


class _Scorer(Protocol):
    """Scores (query, document) pairs with RAW logits, one float per pair (tests pass a fake)."""

    def predict(self, pairs: list[tuple[str, str]], *, batch_size: int) -> object: ...


def sigmoid(x: float) -> float:
    """Numerically stable logistic function; maps any logit into [0, 1]."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class BgeReranker:
    """``Reranker`` for bge-reranker-v2-m3.

    :meth:`rerank` returns ``(index into docs, score)`` pairs, best first, at most ``top_n`` of them.
    **Scores are in 0..1**: the model's raw logit goes through a sigmoid, because the relevance
    threshold in the pipeline config (refusal below the threshold, FR-GEN) is defined on that scale.
    Equal scores keep the original document order. Empty ``docs`` or ``top_n <= 0`` give ``[]``.

    Failures raise :class:`RerankError`; the caller falls back to the fused order and sets the
    ``rerank_fallback`` flag (NFR-AVL-02). The 2 s time limit is also the caller's job.

    ``device`` is ``cuda``, ``cpu`` or ``auto``; ``None`` reads ``EMBEDDING_DEVICE``, then ``auto``.
    The model loads on first use and is shared by threads.
    """

    model_id: str = "bge-reranker-v2-m3"

    def __init__(
        self,
        device: str | None = None,
        batch_size: int | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
        model: _Scorer | None = None,
    ) -> None:
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if max_length < 1:
            raise ValueError("max_length must be at least 1")
        self._requested_device = device
        self._device: str | None = None
        self._batch_size = batch_size
        self.max_length = max_length
        self._model: _Scorer | None = model
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()  # tokenizers are not safe for concurrent calls

    @property
    def device(self) -> str:
        """The resolved device (``cuda``, ``cuda:<n>`` or ``cpu``)."""
        if self._device is None:
            self._device = resolve_device(self._requested_device)
        return self._device

    @property
    def batch_size(self) -> int:
        if self._batch_size is not None:
            return self._batch_size
        return GPU_BATCH_SIZE if is_cuda(self.device) else CPU_BATCH_SIZE

    # -- Reranker -------------------------------------------------------------------------------

    def rerank(self, query: str, docs: list[str], top_n: int) -> list[Scored]:
        if not docs or top_n <= 0:
            return []
        model = self._ensure_model()
        size = self.batch_size
        try:
            with self._infer_lock:
                raw = model.predict([(query, doc) for doc in docs], batch_size=size)
            to_list = getattr(raw, "tolist", None)
            logits = [float(x) for x in cast(Sequence[float], to_list() if callable(to_list) else raw)]
        except Exception as exc:
            raise self._map_error(exc, size) from exc
        if len(logits) != len(docs):
            raise RerankError(f"Reranker returned {len(logits)} scores for {len(docs)} documents")
        if not all(math.isfinite(x) for x in logits):
            raise RerankError("Reranker returned a non-finite score (NaN or infinity)")
        scored = [(i, sigmoid(x)) for i, x in enumerate(logits)]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_n]

    # -- internals ------------------------------------------------------------------------------

    def _map_error(self, exc: Exception, size: int) -> RerankError:
        if is_out_of_memory(exc):
            release_gpu_memory()
            return RerankError(
                f"Reranker ran out of memory on {self.device} with batch_size={size}; "
                "retry with a smaller batch_size or max_length",
                out_of_memory=True,
            )
        return RerankError(f"Reranker failed on {self.device}: {type(exc).__name__}")

    def _ensure_model(self) -> _Scorer:
        model = self._model
        if model is not None:
            return model
        with self._load_lock:
            if self._model is None:
                self._model = self._load()
            return self._model

    def _load(self) -> _Scorer:
        module = import_local_module("sentence_transformers")
        factory = cast(Callable[..., object], module.CrossEncoder)
        device = self.device
        logger.info("loading %s on %s", HF_REPO, device)
        try:
            # Half precision on a GPU: three times faster with the same scores (measured with 30 chunks,
            # 1.4 s -> 0.45 s while the chat model shares the card). On a CPU it stays float32.
            options: dict[str, object] = {}
            if device.startswith("cuda"):
                options["model_kwargs"] = {"torch_dtype": "float16"}
            encoder = factory(HF_REPO, device=device, max_length=self.max_length, **options)
        except Exception as exc:
            if is_out_of_memory(exc):
                release_gpu_memory()
                raise RerankError(
                    f"Reranker ran out of memory while loading on {device}; use device='cpu'",
                    out_of_memory=True,
                ) from exc
            raise LocalModelUnavailableError(
                f"Could not load {HF_REPO} on {device}: {type(exc).__name__}"
            ) from exc
        return _CrossEncoderScorer(encoder)


def _identity(x: object) -> object:
    return x


class _CrossEncoderScorer:
    """Adapts ``sentence_transformers.CrossEncoder`` to ``_Scorer``: raw logits, no activation.

    The default activation of the cross-encoder is switched off so that :func:`sigmoid` is applied
    exactly once, here in the adapter (a second sigmoid would squash all scores into 0.5..0.73).
    """

    def __init__(self, encoder: object) -> None:
        self._encoder = encoder

    def predict(self, pairs: list[tuple[str, str]], *, batch_size: int) -> object:
        predict = cast(Callable[..., object], getattr(self._encoder, "predict"))  # noqa: B009
        return predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            activation_fn=_identity,
        )
