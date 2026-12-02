"""``GET /v1/health`` and ``GET /v1/ready`` (FR-OBS-04)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from aletheia_api.platform.errors import DEFAULT_MESSAGES, ApiError, Error, ErrorCode
from aletheia_api.platform.readiness import CheckStatus, ReadinessChecks, run_checks

router = APIRouter(tags=["ops"])


@router.get(
    "/health",
    summary="Process alive (FR-OBS-04)",
    response_class=JSONResponse,
    responses={200: {"description": "OK"}},
)
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get(
    "/ready",
    summary="Database reachable, active config loaded, LLM provider reachable within 2 s",
    response_class=JSONResponse,
    responses={200: {"description": "Ready"}, 503: {"model": Error, "description": "Error"}},
)
async def ready(request: Request) -> dict[str, Any]:
    checks: ReadinessChecks = request.app.state.readiness_checks
    results = await run_checks(checks)
    statuses = {name: result.status.value for name, result in results.items()}
    if any(result.status is CheckStatus.FAILED for result in results.values()):
        raise ApiError(
            ErrorCode.SERVICE_UNAVAILABLE,
            DEFAULT_MESSAGES[ErrorCode.SERVICE_UNAVAILABLE],
            503,
            details={"checks": statuses},
        )
    return {"status": "ready", "checks": statuses}
