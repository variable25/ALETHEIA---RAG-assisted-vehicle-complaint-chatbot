"""Readiness checks of the running app (FR-OBS-04): database, active config, LLM provider within 2 s.

The database check lives in ``platform/readiness.py``. These two need the services, so they are built here
and look the services up only when a check runs (the app still starts and ``/v1/health`` still answers
when the database or the model server is down).
"""

from __future__ import annotations

import asyncio
import logging

import httpx
from fastapi import FastAPI

from aletheia_api.platform.readiness import (
    CheckResult,
    CheckStatus,
    ReadinessChecks,
    SharedCheck,
    default_checks,
)
from aletheia_api.platform.settings import Settings
from aletheia_api.services.container import get_config_registry

logger = logging.getLogger(__name__)

LLM_CHECK_TIMEOUT_S = 1.5  # inside the 2 s budget of the whole /ready call
CHECK_TTL_S = 5.0


async def _config_check(app: FastAPI) -> CheckResult:
    """OK when an active config can be loaded from the database or, failing that, the default file."""
    registry = get_config_registry(app)
    try:
        await asyncio.to_thread(registry.active)
    except Exception:
        return CheckResult(CheckStatus.FAILED)
    return CheckResult(CheckStatus.OK)


async def _llm_check(settings: Settings) -> CheckResult:
    """The model server answers: Ollama's tag list in development."""
    try:
        async with httpx.AsyncClient(timeout=LLM_CHECK_TIMEOUT_S) as client:
            response = await client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
    except httpx.HTTPError:
        return CheckResult(CheckStatus.FAILED)
    return CheckResult(CheckStatus.OK if response.status_code == 200 else CheckStatus.FAILED)


def app_checks(app: FastAPI, settings: Settings) -> ReadinessChecks:
    checks = default_checks(settings)
    checks["config"] = SharedCheck(lambda: _config_check(app), ttl=CHECK_TTL_S)
    checks["llm"] = SharedCheck(lambda: _llm_check(settings), ttl=CHECK_TTL_S)
    return checks
