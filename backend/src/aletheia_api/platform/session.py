"""Anonymous session ID in an HTTP-only cookie (NFR-PRIV-01, contracts/openapi.yaml ``sessionCookie``).

A random ID, created on the first request and never tied to a person. It decides whose conversations
a request may read. Rate limits, the spend cap and signing come with BE-14; this is the minimum the
conversation store needs. A cookie value that does not look like one of our IDs is ignored and replaced,
so a client cannot choose odd values.
"""

from __future__ import annotations

import re
import secrets

from fastapi import Request, Response

COOKIE_NAME = "aletheia_sid"
COOKIE_MAX_AGE_S = 30 * 24 * 3600  # conversations are deleted after 30 days anyway (NFR-PRIV-02)
_VALID = re.compile(r"^[A-Za-z0-9_-]{32,64}$")


def read_session_id(request: Request) -> str | None:
    value = request.cookies.get(COOKIE_NAME)
    return value if value is not None and _VALID.match(value) else None


def new_session_id() -> str:
    return secrets.token_urlsafe(32)


def set_session_cookie(response: Response, session_id: str, secure: bool) -> None:
    response.set_cookie(
        COOKIE_NAME,
        session_id,
        max_age=COOKIE_MAX_AGE_S,
        httponly=True,
        secure=secure,
        samesite="lax",
        path="/",
    )
