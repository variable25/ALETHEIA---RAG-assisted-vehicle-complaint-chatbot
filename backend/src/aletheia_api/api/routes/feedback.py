"""``POST /v1/feedback``: rate an answer; rating it again replaces the first rating (FR-FB-01..03)."""

from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from aletheia_api.platform.errors import DEFAULT_MESSAGES, ApiError, ErrorCode
from aletheia_api.platform.session import read_session_id
from aletheia_api.services.container import get_feedback_service
from aletheia_api.services.feedback import Reason

router = APIRouter(tags=["feedback"])


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_id: uuid.UUID
    rating: Literal["up", "down"]
    reasons: list[Reason] = Field(default_factory=list[Reason], max_length=6)
    comment: str | None = Field(default=None, max_length=500)


@router.post("/feedback", status_code=201, summary="Rate an answer; repeating updates the rating")
async def post_feedback(body: FeedbackRequest, request: Request) -> Response:
    session_id = read_session_id(request)
    saved = session_id is not None and await get_feedback_service(request.app).submit(
        body.message_id, session_id, body.rating, list(body.reasons), body.comment
    )
    if not saved:  # someone else's answer looks like one that does not exist
        raise ApiError(ErrorCode.NOT_FOUND, DEFAULT_MESSAGES[ErrorCode.NOT_FOUND], 404)
    return Response(status_code=201)
