"""Builds the real services (database pool, models, config) the first time one of them is needed.

Tests put their own services in ``app.state.services`` (see ``create_app``). In production nothing is
built at import or at startup, so the app starts and ``/v1/health`` answers even when Postgres or Ollama
are down. One ``Resources`` bundle holds everything the services share: the connection pool, the repositories
and the model client.
"""

from __future__ import annotations

import logging
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from aletheia_model import (
    BgeM3Embedder,
    LangfuseTracer,
    LLMClient,
    MistralChat,
    NoopTracer,
    OllamaChat,
)
from aletheia_model.interfaces import Tracer
from fastapi import FastAPI

from aletheia_api.generation.answer import AnswerGenerator
from aletheia_api.generation.prompts import PromptStore
from aletheia_api.generation.refusal import CoverageCache
from aletheia_api.generation.rewrite import FollowUpRewriter
from aletheia_api.generation.selection import SelectionNote
from aletheia_api.generation.translate import QuestionTranslator
from aletheia_api.platform.admin_auth import AdminAuth, password_hash_for
from aletheia_api.platform.pipeline_config import load_pipeline_config
from aletheia_api.platform.rate_limit import RateLimiter, SpendGuard
from aletheia_api.platform.request_id import get_request_id, get_trace_id
from aletheia_api.platform.settings import Settings
from aletheia_api.repositories.chunk_repo import ChunkRepository
from aletheia_api.repositories.config_repo import ConfigRepository
from aletheia_api.repositories.conversation_repo import ConversationRepository
from aletheia_api.repositories.db import create_pool
from aletheia_api.repositories.eval_repo import EvalRepository
from aletheia_api.repositories.feedback_repo import FeedbackRepository
from aletheia_api.repositories.ingestion_repo import IngestionRepository
from aletheia_api.repositories.limits_repo import CostRepository, LoginAttemptRepository, RateLimitRepository
from aletheia_api.repositories.record_repo import RecordRepository
from aletheia_api.repositories.retention_repo import RetentionRepository
from aletheia_api.retrieval.hybrid import HybridRetriever
from aletheia_api.retrieval.rerank import RerankStage, create_reranker
from aletheia_api.retrieval.vehicle import VehicleCatalog
from aletheia_api.services.chat import ChatService
from aletheia_api.services.configs import ConfigRegistry
from aletheia_api.services.conversations import ConversationsService
from aletheia_api.services.evals import EvalService
from aletheia_api.services.feedback import FeedbackService
from aletheia_api.services.ingestion import IngestionService
from aletheia_api.services.records import RecordsService


def git_commit() -> str | None:
    """Short hash of the code the API runs, stored with every eval run (FR-EVAL-06). None outside a repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


@dataclass
class Resources:
    """Everything built from the settings. ``services`` maps a service name to the object."""

    pool: Any
    services: dict[str, Any]
    warm_up: Callable[[], None] = lambda: None


def build_tracer(settings: Settings) -> Tracer:
    """Langfuse when both keys are set, otherwise no tracing. Spans carry the request's trace ID."""
    secret = settings.langfuse_secret_key.get_secret_value()
    if not settings.langfuse_public_key or not secret:
        return NoopTracer()
    return LangfuseTracer(
        settings.langfuse_public_key,
        secret,
        settings.langfuse_host,
        trace_id=lambda: get_trace_id() or get_request_id(),
    )


class _CatalogCache:
    """Loads the vehicle catalog on first use and keeps it (the vehicles change only at ingestion)."""

    def __init__(self, load: Callable[[], list[tuple[str, str]]]) -> None:
        self._load = load
        self._catalog: VehicleCatalog | None = None
        self._lock = threading.Lock()

    def __call__(self) -> VehicleCatalog:
        with self._lock:
            if self._catalog is None:
                self._catalog = VehicleCatalog(self._load())
            return self._catalog


def build_resources(settings: Settings) -> Resources:
    config = load_pipeline_config(settings.active_config, settings.config_dir)
    pool = create_pool(settings)
    pool.open(wait=False)
    chunks = ChunkRepository(pool.connection)
    records = RecordRepository(pool.connection)
    conversations = ConversationRepository(pool.connection)
    coverage = CoverageCache(records.get_coverage)
    vehicle_catalog = _CatalogCache(chunks.vehicle_pairs)
    registry = ConfigRegistry(ConfigRepository(pool.connection), settings.config_dir, settings.active_config)
    # The reranker object is always built (it loads its model on first use); the config's reranker_on
    # decides per question whether it is used, so activating another config needs no restart.
    reranker = create_reranker(config.retrieval.model_copy(update={"reranker_on": True}))
    tracer = build_tracer(settings)
    chat_provider = (
        MistralChat(api_key=settings.mistral_api_key.get_secret_value(), model=settings.mistral_chat_model)
        if settings.llm_provider == "mistral"
        else OllamaChat()
    )
    llm = LLMClient(chat=chat_provider, embedder=BgeM3Embedder(), reranker=reranker, tracer=tracer)
    prompts = PromptStore(settings.prompts_dir)
    services: dict[str, Any] = {
        "chat": ChatService(
            retriever=HybridRetriever(chunks, llm, lambda: config.retrieval, vehicles=vehicle_catalog),
            ranker=RerankStage(llm, vehicle_lines=chunks.vehicle_lines),
            records=records,
            generator=AnswerGenerator(llm),
            prompts=prompts,
            config=registry.active,
            count_records=chunks.count_allowed_records,
            coverage=coverage.get,
            translator=QuestionTranslator(llm, prompts),
            rewriter=FollowUpRewriter(llm, prompts, vehicles=vehicle_catalog),
            conversations=conversations,
            spend=SpendGuard(CostRepository(pool.connection), settings.daily_spend_cap_eur),
            selection=SelectionNote(vehicle_catalog, chunks.count_selection),
            vehicles=vehicle_catalog,
            count_facts=lambda q: chunks.count_facts(
                q.make, q.model, q.year_from, q.year_to, q.date_from, q.date_to
            ),
        ),
        "admin_auth": AdminAuth(
            LoginAttemptRepository(pool.connection),
            username=settings.admin_username,
            password_hash=password_hash_for(
                settings.app_env,
                settings.admin_password_hash.get_secret_value(),
                settings.admin_dev_password.get_secret_value(),
            ),
            secret=settings.session_secret.get_secret_value(),
            secure_cookie=settings.session_cookie_secure,
        ),
        "rate_limiter": RateLimiter(
            RateLimitRepository(pool.connection),
            secret=settings.session_secret.get_secret_value(),
            session_per_minute=settings.rate_limit_session_per_min,
            ip_per_day=settings.rate_limit_ip_per_day,
        ),
        "conversations": ConversationsService(conversations, records, chunks),
        "configs": registry,
        "records": RecordsService(records, coverage.get),
        "ingestion": IngestionService(IngestionRepository(pool.connection)),
        "evals": EvalService(
            EvalRepository(pool.connection),
            registry.list,
            testset_dir=Path(settings.eval_testset_dir),
            runs_dir=Path(settings.eval_runs_dir),
            base_url=settings.eval_base_url,
            model_names={
                "chat": settings.mistral_chat_model
                if settings.llm_provider == "mistral"
                else "qwen2.5:7b-instruct"
            },
            git_commit=git_commit,
            cost_per_question_eur=settings.eval_cost_per_question_eur,
        ),
        "retention": RetentionRepository(pool.connection),
        "feedback": FeedbackService(
            FeedbackRepository(pool.connection),
            CostRepository(pool.connection),
            tracer,
            settings.daily_spend_cap_eur,
        ),
    }
    services["tracer"] = tracer

    def warm_up() -> None:
        """Load BGE-M3 and the reranker now (the first call of each loads its weights)."""
        llm.embed(["warm-up"])
        if config.retrieval.reranker_on:
            llm.rerank("warm-up", ["first text", "second text"], 2)

    return Resources(pool=pool, services=services, warm_up=warm_up)


def get_service(app: FastAPI, name: str) -> Any:
    """The service ``name``: a test override if one was given, else the real one (built on first use)."""
    overrides: dict[str, Any] = app.state.services
    if name in overrides:
        return overrides[name]
    return _resources(app).services[name]


_BUILD_LOCK = threading.Lock()


def _resources(app: FastAPI) -> Resources:
    """The shared resources, built once even when the warm-up and the first request ask together."""
    with _BUILD_LOCK:
        resources: Resources | None = getattr(app.state, "resources", None)
        if resources is None:
            resources = build_resources(app.state.settings)
            app.state.resources = resources
        return resources


def warm_up_models(app: FastAPI) -> None:
    """Load the local models in the background. Never raises: the first question loads them if this fails."""
    try:
        _resources(app).warm_up()
    except Exception as exc:
        logging.getLogger(__name__).warning("warm_up_failed", extra={"reason": type(exc).__name__})


def get_chat_service(app: FastAPI) -> ChatService:
    return cast(ChatService, get_service(app, "chat"))


def get_config_registry(app: FastAPI) -> ConfigRegistry:
    return cast(ConfigRegistry, get_service(app, "configs"))


def get_eval_service(app: FastAPI) -> EvalService:
    return cast(EvalService, get_service(app, "evals"))


def get_ingestion_service(app: FastAPI) -> IngestionService:
    return cast(IngestionService, get_service(app, "ingestion"))


def get_feedback_service(app: FastAPI) -> FeedbackService:
    return cast(FeedbackService, get_service(app, "feedback"))


def get_records_service(app: FastAPI) -> RecordsService:
    return cast(RecordsService, get_service(app, "records"))


def get_admin_auth(app: FastAPI) -> AdminAuth:
    return cast(AdminAuth, get_service(app, "admin_auth"))


def get_rate_limiter(app: FastAPI) -> RateLimiter:
    return cast(RateLimiter, get_service(app, "rate_limiter"))


def get_conversations_service(app: FastAPI) -> ConversationsService:
    return cast(ConversationsService, get_service(app, "conversations"))


def close_resources(app: FastAPI) -> None:
    resources: Resources | None = getattr(app.state, "resources", None)
    if resources is not None:
        close = getattr(resources.services.get("tracer"), "close", None)
        if callable(close):
            close()  # a last flush of buffered traces
        resources.pool.close()
