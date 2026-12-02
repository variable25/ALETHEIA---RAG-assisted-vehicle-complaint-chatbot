"""Builds the real ``ChatService`` (database pool, models, config) the first time it is needed.

Tests put their own service on ``app.state.chat_service``. In production nothing is built at import or
at startup, so the app starts and ``/v1/health`` answers even when Postgres or Ollama are down.
"""

from __future__ import annotations

from typing import Any

from aletheia_model import BgeM3Embedder, LLMClient, OllamaChat
from fastapi import FastAPI

from aletheia_api.generation.answer import AnswerGenerator
from aletheia_api.generation.prompts import PromptStore
from aletheia_api.generation.refusal import CoverageCache
from aletheia_api.generation.rewrite import FollowUpRewriter
from aletheia_api.generation.translate import QuestionTranslator
from aletheia_api.platform.pipeline_config import load_pipeline_config
from aletheia_api.platform.settings import Settings
from aletheia_api.repositories.chunk_repo import ChunkRepository
from aletheia_api.repositories.conversation_repo import ConversationRepository
from aletheia_api.repositories.db import create_pool
from aletheia_api.repositories.record_repo import RecordRepository
from aletheia_api.retrieval.hybrid import HybridRetriever
from aletheia_api.retrieval.rerank import RerankStage, create_reranker
from aletheia_api.services.chat import ChatService


def build_chat_service(settings: Settings) -> tuple[ChatService, Any]:
    """Returns the service and the connection pool (closed at shutdown)."""
    config = load_pipeline_config(settings.active_config, settings.config_dir)
    pool = create_pool(settings)
    pool.open(wait=False)
    chunks = ChunkRepository(pool.connection)
    records = RecordRepository(pool.connection)
    # The reranker object is always built (it loads its model on first use); the config's reranker_on
    # decides per question whether it is used, so activating another config needs no restart.
    reranker = create_reranker(config.retrieval.model_copy(update={"reranker_on": True}))
    llm = LLMClient(chat=OllamaChat(), embedder=BgeM3Embedder(), reranker=reranker)
    prompts = PromptStore(settings.prompts_dir)
    service = ChatService(
        retriever=HybridRetriever(chunks, llm, lambda: config.retrieval),
        ranker=RerankStage(llm),
        records=records,
        generator=AnswerGenerator(llm),
        prompts=prompts,
        config=lambda: config,
        count_records=chunks.count_allowed_records,
        coverage=CoverageCache(records.get_coverage).get,
        translator=QuestionTranslator(llm, prompts),
        rewriter=FollowUpRewriter(llm, prompts),
        conversations=ConversationRepository(pool.connection),
    )
    return service, pool


def get_chat_service(app: FastAPI) -> ChatService:
    service: ChatService | None = getattr(app.state, "chat_service", None)
    if service is None:
        service, pool = build_chat_service(app.state.settings)
        app.state.chat_service = service
        app.state.db_pool = pool
    return service


def close_resources(app: FastAPI) -> None:
    pool = getattr(app.state, "db_pool", None)
    if pool is not None:
        pool.close()
