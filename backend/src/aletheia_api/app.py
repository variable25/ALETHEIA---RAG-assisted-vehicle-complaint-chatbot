"""Application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from aletheia_api import __version__
from aletheia_api.api.routes import admin, chat, conversations, feedback, health
from aletheia_api.platform.errors import register_exception_handlers
from aletheia_api.platform.logging import AccessLogMiddleware, configure_logging
from aletheia_api.platform.readiness import ReadinessChecks, default_checks
from aletheia_api.platform.request_id import RequestIdMiddleware
from aletheia_api.platform.settings import Settings, get_settings
from aletheia_api.services.chat import ChatService
from aletheia_api.services.container import close_resources


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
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
        readiness_checks if readiness_checks is not None else default_checks(settings)
    )

    # Last added = outermost: RequestIdMiddleware wraps AccessLogMiddleware, so every access log
    # line and every response (including the generic 500) carries the request ID.
    app.add_middleware(AccessLogMiddleware)
    app.add_middleware(RequestIdMiddleware)
    register_exception_handlers(app)

    app.include_router(health.router, prefix="/v1")
    app.include_router(chat.router, prefix="/v1")
    app.include_router(conversations.router, prefix="/v1")
    app.include_router(feedback.router, prefix="/v1")
    app.include_router(admin.router, prefix="/v1")
    return app
