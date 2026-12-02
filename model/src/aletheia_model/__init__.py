"""aletheia_model: the AI layer (LLMClient gateway, provider interfaces, adapters, pricing).

Importing this package never imports ``torch`` or ``sentence_transformers`` (the ``local`` extra):
the local BGE models load them on first use.
"""

from aletheia_model.client import LLMClient
from aletheia_model.embeddings.bge_m3 import BgeM3Embedder
from aletheia_model.errors import (
    EmbeddingError,
    LLMError,
    LLMInvalidOutputError,
    LLMTimeoutError,
    LLMUnavailableError,
    LocalModelUnavailableError,
    ProviderNotConfiguredError,
    RerankError,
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
from aletheia_model.providers.mistral import MistralChat
from aletheia_model.providers.ollama import OllamaChat
from aletheia_model.reranking.bge_reranker import BgeReranker
from aletheia_model.tracing.langfuse import LangfuseTracer
from aletheia_model.types import Chunk, Completion, Message, Role, Scored, Usage

__version__ = "0.1.0"

__all__ = [
    "BgeM3Embedder",
    "BgeReranker",
    "ChatProvider",
    "Chunk",
    "Completion",
    "EmbeddingError",
    "EmbeddingProvider",
    "LLMClient",
    "LLMError",
    "LLMInvalidOutputError",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "LangfuseTracer",
    "LocalModelUnavailableError",
    "Message",
    "MistralChat",
    "ModelPrice",
    "NoopSpan",
    "NoopTracer",
    "OllamaChat",
    "PriceTable",
    "ProviderNotConfiguredError",
    "RerankError",
    "Reranker",
    "Role",
    "Scored",
    "Span",
    "Tracer",
    "Usage",
    "__version__",
    "default_price_table",
]
