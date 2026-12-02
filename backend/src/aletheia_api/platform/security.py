"""Security headers and request size limit (NFR-SEC-02, NFR-SEC-04, NFR-SEC-05, NFR-SEC-08).

Two small ASGI middlewares:

* ``SecurityHeadersMiddleware`` adds ``X-Content-Type-Options: nosniff``, ``Referrer-Policy``, a
  Content-Security-Policy that allows nothing (the API serves JSON and event streams, never pages, and may
  not be framed), ``Cache-Control: no-store`` (answers, conversations and admin data are per person) and,
  when asked, ``Strict-Transport-Security``.
* ``BodyLimitMiddleware`` refuses a request body above the limit with ``413`` and the contract error shape,
  using ``Content-Length`` when present and counting the bytes when it is not. A question is at most 1,000
  characters, so 64 KiB is generous.
"""

from __future__ import annotations

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from aletheia_api.platform.errors import DEFAULT_MESSAGES, ErrorCode, error_response

DEFAULT_MAX_BODY_BYTES = 64 * 1024
HSTS = "max-age=31536000; includeSubDomains"
_STATIC_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Cache-Control": "no-store",
}


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp, hsts: bool = False) -> None:
        self.app = app
        self._hsts = hsts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in _STATIC_HEADERS.items():
                    headers.setdefault(name, value)
                if self._hsts:
                    headers.setdefault("Strict-Transport-Security", HSTS)
            await send(message)

        await self.app(scope, receive, send_with_headers)


class BodyLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int = DEFAULT_MAX_BODY_BYTES) -> None:
        self.app = app
        self._max = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self._max:
            await self._refuse(scope, receive, send)
            return

        received = 0
        exceeded = False
        refused = False

        async def counting_receive() -> Message:
            # Over the limit the body is cut short instead of raising: FastAPI would turn an exception while
            # reading the body into a 400. The 413 replaces whatever the app then answers.
            nonlocal received, exceeded
            if exceeded:
                return {"type": "http.request", "body": b"", "more_body": False}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self._max:
                    exceeded = True
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal refused
            if not exceeded:
                await send(message)
                return
            if not refused:
                refused = True
                await self._refuse(scope, receive, send)

        await self.app(scope, counting_receive, guarded_send)

    @staticmethod
    async def _refuse(scope: Scope, receive: Receive, send: Send) -> None:
        response = error_response(
            ErrorCode.VALIDATION_ERROR, DEFAULT_MESSAGES[ErrorCode.VALIDATION_ERROR], 413
        )
        await response(scope, receive, send)
