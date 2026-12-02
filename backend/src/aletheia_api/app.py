"""Application factory."""

from __future__ import annotations

from fastapi import FastAPI

from aletheia_api import __version__
from aletheia_api.api.routes import health
from aletheia_api.platform.errors import register_exception_handlers
from aletheia_api.platform.logging import AccessLogMiddleware, configure_logging
from aletheia_api.platform.readiness import ReadinessChecks, default_checks
from aletheia_api.platform.request_id import RequestIdMiddleware
from aletheia_api.platform.settings import Settings, get_settings


def create_app(settings: Settings | None = None, readiness_checks: ReadinessChecks | None = None) -> FastAPI:
    """Build the API. ``readiness_checks`` lets tests replace the real database/config/LLM checks."""
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.service_name)

    # /docs and /redoc are off: the contract is contracts/openapi.yaml, served as /openapi.json.
    app = FastAPI(title="Aletheia API", version=__version__, docs_url=None, redoc_url=None)
    app.state.settings = settings
    app.state.readiness_checks = (
        readiness_checks if readiness_checks is not None else default_checks(settings)
    )

    # Last added = outermost: RequestIdMiddleware wraps AccessLogMiddleware, so every access log
    # line and every response (including the generic 500) carries the request ID.
    app.add_middleware(AccessLogMiddleware)
    app.add_middleware(RequestIdMiddleware)
    register_exception_handlers(app)

    app.include_router(health.router, prefix="/v1")
    return app
