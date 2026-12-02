"""``GET /v1/records/{id}`` and ``GET /v1/filters`` (FR-UI-05, FR-UI-06). Public, read-only."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Query, Request

from aletheia_api.api.schemas.records import FilterOptions, RecordOut
from aletheia_api.platform.errors import DEFAULT_MESSAGES, ApiError, ErrorCode
from aletheia_api.services.container import get_records_service

router = APIRouter(tags=["records"])

# 'recall:23V456000' or 'complaint:11633472': a type, a colon and an identifier of plain characters.
RECORD_ID = r"^(recall|complaint):[A-Za-z0-9._-]{1,40}$"


@router.get(
    "/records/{record_id}",
    summary="Full record with provenance (FR-UI-05, FR-ING-11)",
    response_model_exclude_none=True,
)
async def get_record(request: Request, record_id: Annotated[str, Path(pattern=RECORD_ID)]) -> RecordOut:
    record = await get_records_service(request.app).get(record_id)
    if record is None:
        raise ApiError(ErrorCode.NOT_FOUND, DEFAULT_MESSAGES[ErrorCode.NOT_FOUND], 404)
    return record


@router.get(
    "/filters",
    summary="Filter options with record counts, and data coverage (FR-UI-06)",
    response_model_exclude_none=True,
)
async def get_filters(
    request: Request, make: Annotated[str | None, Query(max_length=100)] = None
) -> FilterOptions:
    return await get_records_service(request.app).filters(make)
