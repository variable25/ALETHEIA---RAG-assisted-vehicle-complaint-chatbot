"""One error shape everywhere (FR-UI-10, NFR-SEC-04).

Body: ``{"error": {"code", "message", "trace_id", "retry_after", "details"}}`` as in the ``Error``
schema of ``contracts/openapi.yaml``. Optional fields that are null are left out. Messages are
user-facing and non-technical; exception text and stack traces never reach the response.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from aletheia_api.platform.request_id import get_request_id, get_trace_id

logger = logging.getLogger(__name__)


class ErrorCode(StrEnum):
    """Values of ``components/schemas/Error/properties/error/properties/code`` in the contract."""

    VALIDATION_ERROR = "validation_error"
    RATE_LIMITED = "rate_limited"
    SPEND_CAP_REACHED = "spend_cap_reached"
    NOT_FOUND = "not_found"
    UNAUTHORIZED = "unauthorized"
    FORBIDDEN = "forbidden"
    CONFLICT = "conflict"
    RUN_IN_PROGRESS = "run_in_progress"
    EMBEDDINGS_INCOMPLETE = "embeddings_incomplete"
    LLM_TIMEOUT = "llm_timeout"
    LLM_UNAVAILABLE = "llm_unavailable"
    SERVICE_UNAVAILABLE = "service_unavailable"
    INTERNAL_ERROR = "internal_error"


# Schema models: only used to describe the error response in FastAPI's /openapi.json.
class ErrorBody(BaseModel):
    code: ErrorCode
    message: str
    trace_id: str | None = None
    retry_after: int | None = None
    details: dict[str, Any] | None = None


class Error(BaseModel):
    error: ErrorBody


DEFAULT_MESSAGES: dict[ErrorCode, str] = {
    ErrorCode.VALIDATION_ERROR: "We could not process that request. Please check your input and try again.",
    ErrorCode.RATE_LIMITED: "You are sending requests too quickly. Please wait a moment and try again.",
    ErrorCode.SPEND_CAP_REACHED: "The daily limit for answers has been reached. Please try again tomorrow.",
    ErrorCode.NOT_FOUND: "We could not find what you were looking for.",
    ErrorCode.UNAUTHORIZED: "Please sign in to continue.",
    ErrorCode.FORBIDDEN: "You do not have access to this.",
    ErrorCode.CONFLICT: "That cannot be done right now.",
    ErrorCode.RUN_IN_PROGRESS: "Another run is already in progress. Please wait for it to finish.",
    ErrorCode.EMBEDDINGS_INCOMPLETE: "The data for this configuration is not ready yet.",
    ErrorCode.LLM_TIMEOUT: "The answer took too long. Please try again.",
    ErrorCode.LLM_UNAVAILABLE: "The answer service is temporarily unavailable. Please try again shortly.",
    ErrorCode.SERVICE_UNAVAILABLE: "The service is not ready right now. Please try again in a moment.",
    ErrorCode.INTERNAL_ERROR: "Something went wrong on our side. Please try again.",
}

# Framework HTTP errors (unknown route, wrong method, ...) mapped to contract codes.
# 405 has no dedicated code in the contract; it is a client mistake, so validation_error.
_STATUS_TO_CODE: dict[int, ErrorCode] = {
    400: ErrorCode.VALIDATION_ERROR,
    401: ErrorCode.UNAUTHORIZED,
    403: ErrorCode.FORBIDDEN,
    404: ErrorCode.NOT_FOUND,
    405: ErrorCode.VALIDATION_ERROR,
    409: ErrorCode.CONFLICT,
    413: ErrorCode.VALIDATION_ERROR,
    422: ErrorCode.VALIDATION_ERROR,
    429: ErrorCode.RATE_LIMITED,
    503: ErrorCode.SERVICE_UNAVAILABLE,
}


class ApiError(Exception):
    """Raise anywhere in a request to produce the contract error response."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        status_code: int,
        retry_after: int | None = None,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after
        self.details = details
        self.headers = headers


def error_response(
    code: ErrorCode,
    message: str,
    status_code: int,
    *,
    retry_after: int | None = None,
    details: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build the JSON error response, omitting null optional fields."""
    body: dict[str, Any] = {"code": code.value, "message": message}
    # TODO(BE-03): trace_id is the Langfuse trace ID once tracing exists. Until then the
    # request ID stands in, so every error still carries an ID support can search for.
    trace_id = get_trace_id() or get_request_id()
    if trace_id:
        body["trace_id"] = trace_id
    if retry_after is not None:
        body["retry_after"] = retry_after
    if details:
        body["details"] = details
    return JSONResponse({"error": body}, status_code=status_code, headers=headers)


def internal_error_response() -> JSONResponse:
    """Generic 500. Deliberately carries no exception text."""
    return error_response(ErrorCode.INTERNAL_ERROR, DEFAULT_MESSAGES[ErrorCode.INTERNAL_ERROR], 500)


async def _handle_api_error(_: Request, exc: Exception) -> JSONResponse:
    err = cast(ApiError, exc)
    return error_response(
        err.code,
        err.message,
        err.status_code,
        retry_after=err.retry_after,
        details=err.details,
        headers=err.headers,
    )


def _field_name(loc: tuple[int | str, ...]) -> str:
    # Drop the "body"/"query"/"path" prefix; keep only the field path (never the input value).
    parts = [str(part) for part in loc[1:]] if len(loc) > 1 else [str(part) for part in loc]
    return ".".join(parts) or "request"


async def _handle_validation_error(_: Request, exc: Exception) -> JSONResponse:
    err = cast(RequestValidationError, exc)
    fields = sorted({_field_name(tuple(e["loc"])) for e in err.errors()})
    return error_response(
        ErrorCode.VALIDATION_ERROR,
        DEFAULT_MESSAGES[ErrorCode.VALIDATION_ERROR],
        400,
        details={"fields": fields},
    )


async def _handle_http_exception(_: Request, exc: Exception) -> JSONResponse:
    err = cast(StarletteHTTPException, exc)
    if err.status_code in _STATUS_TO_CODE:
        code = _STATUS_TO_CODE[err.status_code]
    elif 400 <= err.status_code < 500:
        code = ErrorCode.VALIDATION_ERROR
    else:
        code = ErrorCode.INTERNAL_ERROR
    headers = dict(err.headers) if err.headers else None
    retry_after: int | None = None
    if code is ErrorCode.RATE_LIMITED and headers:
        value = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
        retry_after = int(value) if value is not None and value.isdigit() else None
    # exc.detail is framework text ("Not Found", "Method Not Allowed"): replaced by our own message.
    return error_response(
        code, DEFAULT_MESSAGES[code], err.status_code, retry_after=retry_after, headers=headers
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Install handlers for expected errors.

    Unhandled exceptions are not registered here: they are caught by ``AccessLogMiddleware``,
    which sits inside ``RequestIdMiddleware`` so the 500 still carries the request ID header.
    """
    app.add_exception_handler(ApiError, _handle_api_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_exception)
