"""aletheia_model: the AI layer (LLMClient gateway, provider interfaces, adapters, pricing)."""

from aletheia_model.client import LLMClient
from aletheia_model.errors import (
    LLMError,
    LLMInvalidOutputError,
    LLMTimeoutError,
    LLMUnavailableError,
    ProviderNotConfiguredError,
)
from aletheia_model.interfaces import (
    ChatProvider,
    EmbeddingProvider,
    NoopSpan,
    NoopTracer,
    Reranker,
    Span,
    Tracer,
)
from aletheia_model.pricing import ModelPrice, PriceTable, default_price_table
from aletheia_model.providers.ollama import OllamaChat
from aletheia_model.types import Chunk, Completion, Message, Role, Scored, Usage

__version__ = "0.1.0"

__all__ = [
    "ChatProvider",
    "Chunk",
    "Completion",
    "EmbeddingProvider",
    "LLMClient",
    "LLMError",
    "LLMInvalidOutputError",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "Message",
    "ModelPrice",
    "NoopSpan",
    "NoopTracer",
    "OllamaChat",
    "PriceTable",
    "ProviderNotConfiguredError",
    "Reranker",
    "Role",
    "Scored",
    "Span",
    "Tracer",
    "Usage",
    "__version__",
    "default_price_table",
]
