"""``/v1/conversations``: list, read, rename and delete the conversations of this session (FR-UI-07)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Request, Response

from aletheia_api.api.schemas.conversations import Conversation, ConversationSummary, RenameRequest
from aletheia_api.platform.errors import DEFAULT_MESSAGES, ApiError, ErrorCode
from aletheia_api.platform.session import read_session_id
from aletheia_api.services.container import get_conversations_service

router = APIRouter(tags=["chat"])


def _not_found() -> ApiError:
    # Another session's conversation looks exactly like one that does not exist.
    return ApiError(ErrorCode.NOT_FOUND, DEFAULT_MESSAGES[ErrorCode.NOT_FOUND], 404)


@router.get("/conversations", summary="Last 30 conversations of this session (FR-UI-07)")
async def list_conversations(request: Request) -> list[ConversationSummary]:
    session_id = read_session_id(request)
    if session_id is None:  # no cookie yet: nothing can belong to this client
        return []
    return await get_conversations_service(request.app).list(session_id)


@router.get(
    "/conversations/{conversation_id}",
    summary="Conversation with messages (owner only)",
    response_model_exclude_none=True,  # optional fields are left out, as the contract has them
)
async def get_conversation(conversation_id: uuid.UUID, request: Request) -> Conversation:
    session_id = read_session_id(request)
    conversation = (
        await get_conversations_service(request.app).get(conversation_id, session_id) if session_id else None
    )
    if conversation is None:
        raise _not_found()
    return conversation


@router.patch("/conversations/{conversation_id}", status_code=204, summary="Rename")
async def rename_conversation(conversation_id: uuid.UUID, body: RenameRequest, request: Request) -> Response:
    session_id = read_session_id(request)
    renamed = session_id is not None and await get_conversations_service(request.app).rename(
        conversation_id, session_id, body.title
    )
    if not renamed:
        raise _not_found()
    return Response(status_code=204)


@router.delete("/conversations/{conversation_id}", status_code=204, summary="Delete permanently (not hidden)")
async def delete_conversation(conversation_id: uuid.UUID, request: Request) -> Response:
    session_id = read_session_id(request)
    deleted = session_id is not None and await get_conversations_service(request.app).delete(
        conversation_id, session_id
    )
    if not deleted:
        raise _not_found()
    return Response(status_code=204)
