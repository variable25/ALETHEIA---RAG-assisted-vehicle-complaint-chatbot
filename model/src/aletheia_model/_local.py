"""Helpers shared by the local model adapters (BGE-M3, bge-reranker-v2-m3).

Nothing here imports ``torch`` or ``sentence_transformers`` at import time, so the package and its
unit tests work without the ``local`` extra (CI does not install it).
"""

from __future__ import annotations

import importlib
import logging
import os
from types import ModuleType
from typing import Final, Protocol, cast

from aletheia_model.errors import LocalModelUnavailableError

logger = logging.getLogger(__name__)

DEVICE_ENV_VAR: Final = "EMBEDDING_DEVICE"
MISSING_EXTRA_HINT: Final = "Install the local extra (uv sync --extra local) to use the local BGE models."


class _CudaApi(Protocol):
    """The part of ``torch.cuda`` used here (typed locally so pyright works without the extra)."""

    def is_available(self) -> bool: ...

    def empty_cache(self) -> None: ...


def import_local_module(name: str) -> ModuleType:
    """Import a module of the optional ``local`` extra, or raise ``LocalModelUnavailableError``."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise LocalModelUnavailableError(f"{name} is not installed. {MISSING_EXTRA_HINT}") from exc


def _torch_cuda() -> _CudaApi | None:
    """``torch.cuda`` if torch is importable, else None."""
    try:
        return cast(_CudaApi, importlib.import_module("torch").cuda)
    except ImportError:
        return None


def cuda_available() -> bool:
    """True when a CUDA GPU is usable. False when torch is not installed."""
    cuda = _torch_cuda()
    return cuda is not None and bool(cuda.is_available())


def resolve_device(requested: str | None) -> str:
    """Turn a device setting into ``cuda``, ``cuda:<n>`` or ``cpu``.

    ``requested`` falls back to the ``EMBEDDING_DEVICE`` environment variable, then to ``auto``.
    ``auto`` picks ``cuda`` when available, else ``cpu`` (D-12: GPU for the corpus, CPU on the server).
    """
    value = (requested or "").strip() or os.environ.get(DEVICE_ENV_VAR, "").strip() or "auto"
    value = value.lower()
    if value == "auto":
        return "cuda" if cuda_available() else "cpu"
    if value == "cpu" or value == "cuda" or (value.startswith("cuda:") and value[5:].isdigit()):
        return value
    raise LocalModelUnavailableError(f"Unsupported device {value!r}: use 'cuda', 'cpu' or 'auto'")


def is_cuda(device: str) -> bool:
    return device.startswith("cuda")


_OOM_PHRASES: Final = (
    "out of memory",
    "can't allocate memory",
    "cannot allocate memory",
    "not enough memory",
)


def is_out_of_memory(exc: BaseException) -> bool:
    """Detect CUDA/CPU out-of-memory errors without importing torch."""
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    message = str(exc).lower()
    return any(phrase in message for phrase in _OOM_PHRASES)


def release_gpu_memory() -> None:  # pragma: no cover - needs a GPU
    """Best effort: give cached CUDA memory back after an out-of-memory error."""
    try:
        cuda = _torch_cuda()
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    except Exception:
        logger.debug("could not empty the CUDA cache", exc_info=True)
