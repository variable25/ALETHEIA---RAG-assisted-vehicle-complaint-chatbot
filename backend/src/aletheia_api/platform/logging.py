"""JSON logging with request and trace IDs (FR-OBS-03) and the access log.

Every line is one JSON object: ``timestamp`` (ISO-8601 UTC), ``level``, ``service``,
``message``, ``request_id``, ``trace_id`` plus any ``extra`` fields. No query strings, request
bodies or secrets are ever logged here.
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import UTC, datetime
from typing import IO, Any

from pythonjsonlogger.json import JsonFormatter
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from aletheia_api.platform.errors import internal_error_response
from aletheia_api.platform.request_id import get_request_id, get_trace_id

access_logger = logging.getLogger("aletheia_api.access")
_error_logger = logging.getLogger("aletheia_api.errors")

_HANDLER_NAME = "aletheia-json"


class ContextFilter(logging.Filter):
    """Stamp service name and the per-request IDs onto every record."""

    def __init__(self, service: str) -> None:
        super().__init__()
        self._service = service

    def filter(self, record: logging.LogRecord) -> bool:
        record.service = self._service
        record.request_id = get_request_id()
        record.trace_id = get_trace_id()
        return True


class AletheiaJsonFormatter(JsonFormatter):
    def add_fields(
        self, log_data: dict[str, Any], record: logging.LogRecord, message_dict: dict[str, Any]
    ) -> None:
        super().add_fields(log_data, record, message_dict)
        log_data["timestamp"] = datetime.fromtimestamp(record.created, tz=UTC).isoformat(
            timespec="milliseconds"
        )
        log_data["level"] = record.levelname
        log_data.pop("levelname", None)
        log_data.pop("color_message", None)  # uvicorn's ANSI-coloured duplicate of message


def configure_logging(
    level: str = "INFO", service: str = "aletheia-api", stream: IO[str] | None = None
) -> None:
    """Route all logging (including uvicorn's) through one JSON handler. Safe to call repeatedly."""
    root = logging.getLogger()
    for existing in [h for h in root.handlers if h.get_name() == _HANDLER_NAME]:
        root.removeHandler(existing)

    handler = logging.StreamHandler(stream or sys.stdout)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(
        AletheiaJsonFormatter("%(timestamp)s %(level)s %(service)s %(message)s %(request_id)s %(trace_id)s")
    )
    handler.addFilter(ContextFilter(service))
    root.addHandler(handler)
    root.setLevel(level.upper())

    # uvicorn installs its own plain-text handlers; hand its logs to ours and silence its
    # access log (AccessLogMiddleware writes a structured one with request IDs).
    for name in ("uvicorn", "uvicorn.error"):
        uv_logger = logging.getLogger(name)
        uv_logger.handlers.clear()
        uv_logger.propagate = True
    # Client libraries log full request URLs at INFO; keep them out of our logs.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    uv_access = logging.getLogger("uvicorn.access")
    uv_access.handlers.clear()
    uv_access.propagate = False


class AccessLogMiddleware:
    """One access-log line per request, and the last-resort handler for unhandled exceptions.

    An unexpected exception is logged with its traceback (server side only) and answered with a
    generic 500 in the standard error shape. It sits inside ``RequestIdMiddleware`` so that
    response still gets the ``X-Request-ID`` header.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started_at = time.perf_counter()
        status = 499  # nothing was sent (client went away before a response)
        response_started = False

        async def send_tracking(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                status = message["status"]
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, send_tracking)
        except Exception:
            _error_logger.exception(
                "unhandled_exception", extra={"method": scope["method"], "path": scope["path"]}
            )
            if response_started:
                raise
            await internal_error_response()(scope, receive, send_tracking)
        finally:
            access_logger.info(
                "request",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],  # never the query string
                    "status": status,
                    "duration_ms": round((time.perf_counter() - started_at) * 1000, 1),
                },
            )
