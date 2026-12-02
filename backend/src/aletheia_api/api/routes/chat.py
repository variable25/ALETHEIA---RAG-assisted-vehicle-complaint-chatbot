"""``POST /v1/chat``: the answer as server-sent events (FR-GEN-05)."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from fastapi import APIRouter, Request
from sse_starlette.sse import EventSourceResponse

from aletheia_api.api.schemas.chat import ChatRequest
from aletheia_api.platform.request_id import get_request_id
from aletheia_api.services.chat import ChatService, SseEvent
from aletheia_api.services.container import get_chat_service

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
    trace_id = get_request_id() or "unknown"
    return EventSourceResponse(_encode(service.stream(body, trace_id)), ping=15)
