"""Application factory."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from aletheia_api import __version__
from aletheia_api.api.routes import admin, chat, conversations, feedback, health, records
from aletheia_api.jobs.retention import run_forever
from aletheia_api.platform.errors import register_exception_handlers
from aletheia_api.platform.logging import AccessLogMiddleware, configure_logging
from aletheia_api.platform.readiness import ReadinessChecks
from aletheia_api.platform.request_id import RequestIdMiddleware
from aletheia_api.platform.security import BodyLimitMiddleware, SecurityHeadersMiddleware
from aletheia_api.platform.settings import Settings, get_settings
from aletheia_api.services.chat import ChatService
from aletheia_api.services.container import close_resources, get_service, warm_up_models
from aletheia_api.services.health import app_checks


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    job: asyncio.Task[None] | None = None
    if settings.retention_enabled:  # NFR-PRIV-02: delete old conversations, feedback text and counters daily
        job = asyncio.create_task(run_forever(lambda: get_service(app, "retention")))
    warm: asyncio.Task[None] | None = None
    # Tests pass empty readiness checks and fake services: they must never load real models.
    if settings.warmup_models and app.state.readiness_checks:
        warm = asyncio.create_task(asyncio.to_thread(warm_up_models, app))
    try:
        yield
    finally:
        if job is not None:
            job.cancel()
        if warm is not None:
            warm.cancel()
        close_resources(app)


def create_app(
    settings: Settings | None = None,
    readiness_checks: ReadinessChecks | None = None,
    chat_service: ChatService | None = None,
    services: Mapping[str, Any] | None = None,
) -> FastAPI:
    """Build the API. Tests pass fake readiness checks and fake services (``chat_service``, ``services``)."""
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.service_name)

    # /docs and /redoc are off: the contract is contracts/openapi.yaml, served as /openapi.json.
    app = FastAPI(
        title="Aletheia API", version=__version__, docs_url=None, redoc_url=None, lifespan=_lifespan
    )
    app.state.settings = settings
    # Services not given here are built on first use (services/container.py).
    app.state.services = dict(services or {})
    if chat_service is not None:
        app.state.services["chat"] = chat_service
    app.state.readiness_checks = (
        readiness_checks if readiness_checks is not None else app_checks(app, settings)
    )

    # Last added = outermost: RequestIdMiddleware wraps AccessLogMiddleware, so every access log
    # line and every response (including the generic 500) carries the request ID.
    app.add_middleware(AccessLogMiddleware)
    app.add_middleware(BodyLimitMiddleware, max_bytes=settings.max_body_bytes)
    app.add_middleware(SecurityHeadersMiddleware, hsts=settings.session_cookie_secure)
    app.add_middleware(RequestIdMiddleware)
    register_exception_handlers(app)

    app.include_router(health.router, prefix="/v1")
    app.include_router(chat.router, prefix="/v1")
    app.include_router(conversations.router, prefix="/v1")
    app.include_router(feedback.router, prefix="/v1")
    app.include_router(records.router, prefix="/v1")
    app.include_router(admin.router, prefix="/v1")
    return app
