"""``POST /v1/admin/login`` and ``POST /v1/admin/logout`` (FR-ADM-01)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from aletheia_api.api.deps import require_admin
from aletheia_api.platform.admin_auth import AdminAuth, AdminUser
from aletheia_api.platform.rate_limit import client_ip
from aletheia_api.platform.settings import Settings
from aletheia_api.services.container import get_admin_auth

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
