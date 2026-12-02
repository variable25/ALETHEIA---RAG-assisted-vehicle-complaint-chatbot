"""BGE-M3 dense embedder. Implements ``EmbeddingProvider`` (SRS §6.4, D-12).

The corpus is embedded once on the laptop GPU, questions are embedded on the server CPU. Both use
this class; only the device differs (``EMBEDDING_DEVICE``: ``cuda``, ``cpu`` or ``auto``).

``torch`` and ``sentence_transformers`` come from the optional ``local`` extra and are imported only
when the model is first used, so importing ``aletheia_model`` never needs them.
"""

from __future__ import annotations

import logging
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
from aletheia_model.errors import EmbeddingError, LocalModelUnavailableError

logger = logging.getLogger(__name__)

HF_REPO: Final = "BAAI/bge-m3"
DIMENSION: Final = 1024
DEFAULT_MAX_LENGTH: Final = 512
GPU_BATCH_SIZE: Final = 32
CPU_BATCH_SIZE: Final = 8


class _Encoder(Protocol):
    """The part of ``SentenceTransformer`` this adapter uses (tests pass a fake)."""

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> object: ...


class _SentenceTransformer(_Encoder, Protocol):
    """``SentenceTransformer`` as far as the loader touches it."""

    max_seq_length: int

    def half(self) -> object: ...


def _rows(output: object) -> list[list[float]]:
    to_list = getattr(output, "tolist", None)
    data = to_list() if callable(to_list) else output
    return [[float(x) for x in row] for row in cast(Sequence[Sequence[float]], data)]


class BgeM3Embedder:
    """``EmbeddingProvider`` for BGE-M3: dense, 1024 dimensions, L2-normalised (cosine = dot product).

    ``device`` is ``cuda``, ``cpu`` or ``auto`` (cuda when available); ``None`` reads ``EMBEDDING_DEVICE``
    and falls back to ``auto``. ``batch_size`` defaults to 32 on GPU and 8 on CPU. ``use_fp16`` defaults
    to true on CUDA only and is ignored on CPU. The model loads on first use and is shared by threads.
    """

    model_id: str = "bge-m3"
    dimension: int = DIMENSION

    def __init__(
        self,
        device: str | None = None,
        batch_size: int | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
        use_fp16: bool | None = None,
        model: _Encoder | None = None,
    ) -> None:
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if max_length < 1:
            raise ValueError("max_length must be at least 1")
        self._requested_device = device
        self._device: str | None = None
        self._batch_size = batch_size
        self.max_length = max_length
        self._use_fp16 = use_fp16
        self._model: _Encoder | None = model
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

    @property
    def use_fp16(self) -> bool:
        """Half precision is only used on CUDA."""
        wanted = True if self._use_fp16 is None else self._use_fp16
        return wanted and is_cuda(self.device)

    # -- EmbeddingProvider ----------------------------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed ``texts`` in batches. The result has one 1024-dim unit vector per text, in order."""
        if not texts:
            return []
        model = self._ensure_model()
        size = self.batch_size
        with self._infer_lock:
            vectors: list[list[float]] = []
            for start in range(0, len(texts), size):
                batch = texts[start : start + size]
                try:
                    output = model.encode(
                        batch,
                        batch_size=size,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                    rows = _rows(output)
                except EmbeddingError:
                    raise
                except Exception as exc:
                    raise self._map_error(exc, size) from exc
                if len(rows) != len(batch) or any(len(row) != DIMENSION for row in rows):
                    raise EmbeddingError(
                        f"BGE-M3 returned an unexpected shape for a batch of {len(batch)} texts "
                        f"(expected {DIMENSION} dimensions)"
                    )
                vectors.extend(rows)
        return vectors

    # -- internals ------------------------------------------------------------------------------

    def _map_error(self, exc: Exception, size: int) -> EmbeddingError:
        if is_out_of_memory(exc):
            release_gpu_memory()
            return EmbeddingError(
                f"BGE-M3 ran out of memory on {self.device} with batch_size={size}; "
                "retry with a smaller batch_size or max_length",
                out_of_memory=True,
            )
        return EmbeddingError(f"BGE-M3 failed on {self.device}: {type(exc).__name__}")

    def _ensure_model(self) -> _Encoder:
        model = self._model
        if model is not None:
            return model
        with self._load_lock:
            if self._model is None:
                self._model = self._load()
            return self._model

    def _load(self) -> _Encoder:
        module = import_local_module("sentence_transformers")
        factory = cast(Callable[..., _SentenceTransformer], module.SentenceTransformer)
        device = self.device
        logger.info("loading %s on %s (fp16=%s)", HF_REPO, device, self.use_fp16)
        try:
            model = factory(HF_REPO, device=device)
            model.max_seq_length = self.max_length
            if self.use_fp16:
                model.half()
        except Exception as exc:
            if is_out_of_memory(exc):
                release_gpu_memory()
                raise EmbeddingError(
                    f"BGE-M3 ran out of memory while loading on {device}; use device='cpu'",
                    out_of_memory=True,
                ) from exc
            raise LocalModelUnavailableError(
                f"Could not load {HF_REPO} on {device}: {type(exc).__name__}"
            ) from exc
        return model
