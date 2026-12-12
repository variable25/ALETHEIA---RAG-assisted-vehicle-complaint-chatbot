"""Readiness checks of the running app (FR-OBS-04): database, active config, LLM provider within 2 s.

The database check lives in ``platform/readiness.py``. These two need the services, so they are built here
and look the services up only when a check runs (the app still starts and ``/v1/health`` still answers
when the database or the model server is down).
"""

from __future__ import annotations

import asyncio
import logging

import httpx
from aletheia_model.providers.mistral import MistralSettings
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


def _llm_probe(settings: Settings) -> tuple[str, dict[str, str]]:
    """URL and headers of a free "are you there?" call to the provider the app is set to use."""
    if settings.llm_provider == "mistral":
        key = settings.mistral_api_key.get_secret_value()
        base_url = MistralSettings().mistral_base_url.rstrip("/")
        return f"{base_url}/v1/models", {"Authorization": f"Bearer {key}"}
    return f"{settings.ollama_base_url.rstrip('/')}/api/tags", {}


async def _llm_check(settings: Settings) -> CheckResult:
    """The configured model server answers: Mistral's or Ollama's model list (no tokens, no cost)."""
    url, headers = _llm_probe(settings)
    reason: str
    try:
        async with httpx.AsyncClient(timeout=LLM_CHECK_TIMEOUT_S) as client:
            response = await client.get(url, headers=headers)
        if response.status_code == 200:
            return CheckResult(CheckStatus.OK)
        reason = f"status {response.status_code}"
    except httpx.HTTPError as exc:
        reason = type(exc).__name__  # class name only: messages can contain addresses
    logger.warning(
        "readiness_check_failed",
        extra={"check": "llm", "provider": settings.llm_provider, "reason": reason},
    )
    return CheckResult(CheckStatus.FAILED)


def app_checks(app: FastAPI, settings: Settings) -> ReadinessChecks:
    checks = default_checks(settings)
    checks["config"] = SharedCheck(lambda: _config_check(app), ttl=CHECK_TTL_S)
    checks["llm"] = SharedCheck(lambda: _llm_check(settings), ttl=CHECK_TTL_S)
    return checks
