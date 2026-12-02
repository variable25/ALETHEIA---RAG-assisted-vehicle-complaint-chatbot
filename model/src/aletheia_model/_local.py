"""Helpers shared by the local model adapters (BGE-M3, bge-reranker-v2-m3).

Nothing here imports ``torch`` or ``sentence_transformers`` at import time, so the package and its
unit tests work without the ``local`` extra (CI does not install it).
"""

from __future__ import annotations

import logging
import os
from typing import Final

from aletheia_model.errors import LocalModelUnavailableError

logger = logging.getLogger(__name__)

DEVICE_ENV_VAR: Final = "EMBEDDING_DEVICE"
MISSING_EXTRA_HINT: Final = "Install the local extra (uv sync --extra local) to use the local BGE models."


def cuda_available() -> bool:
    """True when a CUDA GPU is usable. False when torch is not installed."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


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


def is_out_of_memory(exc: BaseException) -> bool:
    """Detect CUDA/CPU out-of-memory errors without importing torch."""
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def release_gpu_memory() -> None:  # pragma: no cover - needs a GPU
    """Best effort: give cached CUDA memory back after an out-of-memory error."""
    import sys

    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        logger.debug("could not empty the CUDA cache", exc_info=True)
