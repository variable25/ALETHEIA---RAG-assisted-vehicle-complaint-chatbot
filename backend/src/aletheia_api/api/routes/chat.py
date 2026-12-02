"""``POST /v1/chat``: the answer as server-sent events (FR-GEN-05)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from fastapi import APIRouter, Request
from sse_starlette.sse import EventSourceResponse

from aletheia_api.api.schemas.chat import ChatRequest
from aletheia_api.platform.errors import DEFAULT_MESSAGES, ApiError, ErrorCode
from aletheia_api.platform.rate_limit import client_ip
from aletheia_api.platform.request_id import get_request_id, trace_id_var
from aletheia_api.platform.session import new_session_id, read_session_id, set_session_cookie
from aletheia_api.platform.settings import Settings
from aletheia_api.services.chat import ChatService, SseEvent
from aletheia_api.services.container import get_chat_service, get_rate_limiter

router = APIRouter(tags=["chat"])


async def _encode(events: AsyncGenerator[SseEvent, None]) -> AsyncGenerator[dict[str, Any], None]:
    # aclosing: when the client leaves (Stop), the service generator is closed and the LLM call cancelled.
    async with aclosing(events) as stream:
        async for item in stream:
            yield {"event": item.event, "data": item.data.model_dump_json(exclude_none=True)}


@router.post(
    "/chat",
    summary="Ask a question; streams the answer as server-sent events",
    response_class=EventSourceResponse,
)
async def chat(body: ChatRequest, request: Request) -> EventSourceResponse:
    service: ChatService = get_chat_service(request.app)
    settings: Settings = request.app.state.settings
    session_id = read_session_id(request)
    is_new_session = session_id is None
    session_id = session_id or new_session_id()
    # NFR-AVL-04: 20 questions a minute per session, 200 a day per IP. Checked first.
    limited = await asyncio.to_thread(
        get_rate_limiter(request.app).check,
        session_id,
        client_ip(request, settings.trust_forwarded_for),
    )
    if limited is not None:
        raise ApiError(
            ErrorCode.RATE_LIMITED,
            DEFAULT_MESSAGES[ErrorCode.RATE_LIMITED],
            429,
            retry_after=limited.retry_after,
            headers={"Retry-After": str(limited.retry_after)},
        )
    # A conversation ID that is not this session's looks exactly like one that does not exist (no probing).
    if body.conversation_id is not None and not await service.ensure_conversation(
        body.conversation_id, session_id
    ):
        raise ApiError(ErrorCode.NOT_FOUND, DEFAULT_MESSAGES[ErrorCode.NOT_FOUND], 404)
    trace_id = get_request_id() or "unknown"
    trace_id_var.set(trace_id)  # FR-OBS-01: this request is one trace; spans and error bodies carry it
    response = EventSourceResponse(_encode(service.stream(body, trace_id, session_id)), ping=15)
    if is_new_session:
        set_session_cookie(response, session_id, settings.session_cookie_secure)
    return response
