"""``POST /v1/admin/login`` and ``POST /v1/admin/logout`` (FR-ADM-01)."""

from __future__ import annotations

import asyncio
import datetime
import uuid
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from aletheia_api.api.deps import require_admin
from aletheia_api.platform.admin_auth import AdminAuth, AdminUser
from aletheia_api.platform.errors import DEFAULT_MESSAGES, ApiError, ErrorCode
from aletheia_api.platform.rate_limit import client_ip
from aletheia_api.platform.settings import Settings
from aletheia_api.services.configs import ConfigNotFoundError, ConfigView, EmbeddingsIncompleteError
from aletheia_api.services.container import get_admin_auth, get_config_registry, get_feedback_service
from aletheia_api.services.feedback import Costs

router = APIRouter(prefix="/admin", tags=["admin"])


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=200)
    password: SecretStr = Field(min_length=1, max_length=500)


@router.post(
    "/login", status_code=204, summary="Admin sign-in; 5 failures in 10 min per IP block it for 15 min"
)
async def login(body: LoginRequest, request: Request) -> Response:
    settings: Settings = request.app.state.settings
    auth: AdminAuth = get_admin_auth(request.app)
    token = await asyncio.to_thread(
        auth.login,
        body.username,
        body.password.get_secret_value(),
        client_ip(request, settings.trust_forwarded_for),
    )
    response = Response(status_code=204)
    auth.set_cookie(response, token)
    return response


@router.post("/logout", status_code=204, summary="Sign out")
async def logout(_: AdminUser = Depends(require_admin)) -> Response:  # noqa: B008 (FastAPI dependency)
    response = Response(status_code=204)
    AdminAuth.clear_cookie(response)
    return response


class PipelineConfigOut(BaseModel):
    id: uuid.UUID
    name: str
    version: int
    file_path: str
    is_active: bool
    immutable: bool
    embeddings_complete: bool
    eval_runs: int
    settings: dict[str, Any]


def _out(view: ConfigView) -> PipelineConfigOut:
    return PipelineConfigOut(**{f: getattr(view, f) for f in PipelineConfigOut.model_fields})


@router.get("/configs", summary="Configs loaded from model/configs/*.yaml (read-only, D-18)")
async def list_configs(request: Request, _: AdminUser = Depends(require_admin)) -> list[PipelineConfigOut]:  # noqa: B008
    views = await asyncio.to_thread(get_config_registry(request.app).list)
    return [_out(v) for v in views]


@router.post("/configs/{config_id}/activate", summary="Make this the active config for new questions")
async def activate_config(
    config_id: uuid.UUID,
    request: Request,
    _: AdminUser = Depends(require_admin),  # noqa: B008
) -> PipelineConfigOut:
    try:
        view = await asyncio.to_thread(get_config_registry(request.app).activate, config_id)
    except ConfigNotFoundError:
        raise ApiError(ErrorCode.NOT_FOUND, DEFAULT_MESSAGES[ErrorCode.NOT_FOUND], 404) from None
    except EmbeddingsIncompleteError:
        raise ApiError(
            ErrorCode.EMBEDDINGS_INCOMPLETE, DEFAULT_MESSAGES[ErrorCode.EMBEDDINGS_INCOMPLETE], 409
        ) from None
    return _out(view)


class FeedbackOut(BaseModel):
    id: uuid.UUID
    message_id: uuid.UUID | None = None
    conversation_id: uuid.UUID | None = None
    rating: str
    reasons: list[str]
    comment: str | None = None
    config_id: uuid.UUID | None = None
    trace_id: str | None = None
    question_text: str | None = None
    created_at: datetime.datetime
    updated_at: datetime.datetime


@router.get("/feedback", summary="Feedback list (FR-ADM-05)", response_model_exclude_none=True)
async def list_feedback(
    request: Request,
    rating: Literal["up", "down"] | None = None,
    reason: str | None = None,
    config_id: uuid.UUID | None = None,
    since: datetime.date | None = None,
    _: AdminUser = Depends(require_admin),  # noqa: B008
) -> list[FeedbackOut]:
    rows = await get_feedback_service(request.app).list(rating, reason, config_id, since)
    return [FeedbackOut(**{f: getattr(r, f) for f in FeedbackOut.model_fields}) for r in rows]


@router.get("/costs", summary="Daily cost totals and today's spend against the cap (FR-OBS-02, NFR-SEC-08)")
async def costs(request: Request, _: AdminUser = Depends(require_admin)) -> Costs:  # noqa: B008
    return await get_feedback_service(request.app).costs()
