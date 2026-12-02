"""FR-UI-10 (one non-technical error shape, no stack traces), NFR-SEC-04 (schema validation => 400)."""

from __future__ import annotations

import httpx
import pytest
from aletheia_api.platform.errors import DEFAULT_MESSAGES, ApiError, ErrorCode
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ERROR_KEYS = {"code", "message", "trace_id", "retry_after", "details"}


class Body(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def _add_test_routes(app: FastAPI) -> None:
    @app.post("/v1/_echo")
    async def echo(body: Body) -> dict[str, str]:
        return {"question": body.question}

    @app.get("/v1/_boom")
    async def boom() -> None:
        raise RuntimeError("secret-internal-detail: password=hunter2")

    @app.get("/v1/_api_error")
    async def api_error() -> None:
        raise ApiError(
            ErrorCode.RATE_LIMITED,
            "Slow down.",
            429,
            retry_after=17,
            details={"limit": "per_minute"},
            headers={"Retry-After": "17"},
        )

    @app.get("/v1/_http_error/{status}")
    async def http_error(status: int) -> None:
        raise HTTPException(status_code=status, detail="Technical framework text")


def _assert_error_shape(payload: dict[str, object]) -> dict[str, object]:
    assert set(payload) == {"error"}
    error = payload["error"]
    assert isinstance(error, dict)
    assert set(error) <= ERROR_KEYS
    assert {"code", "message"} <= set(error)
    assert error["code"] in {c.value for c in ErrorCode}
    assert "null" not in str(error).lower()
    assert None not in error.values()  # null optionals are omitted
    return error


async def test_FR_UI_10_404_uses_error_shape(client: httpx.AsyncClient) -> None:
    response = await client.get("/v1/nope")
    assert response.status_code == 404
    error = _assert_error_shape(response.json())
    assert error["code"] == "not_found"
    assert error["message"] == DEFAULT_MESSAGES[ErrorCode.NOT_FOUND]
    assert "Not Found" not in response.text  # framework text is replaced


async def test_FR_UI_10_405_uses_error_shape_and_keeps_allow_header(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/health")
    assert response.status_code == 405
    error = _assert_error_shape(response.json())
    assert error["code"] == "validation_error"
    assert "GET" in response.headers["allow"]


async def test_FR_UI_10_error_carries_trace_id_equal_to_request_id(client: httpx.AsyncClient) -> None:
    response = await client.get("/v1/nope", headers={"X-Request-ID": "abc-123"})
    assert response.json()["error"]["trace_id"] == "abc-123"


async def test_NFR_SEC_04_invalid_body_is_400_validation_error(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    _add_test_routes(app)
    response = await client.post("/v1/_echo", json={"question": ""})
    assert response.status_code == 400
    error = _assert_error_shape(response.json())
    assert error["code"] == "validation_error"
    assert error["details"] == {"fields": ["question"]}


async def test_NFR_SEC_04_overlong_and_missing_fields_are_400(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    _add_test_routes(app)
    too_long = await client.post("/v1/_echo", json={"question": "x" * 1001})
    missing = await client.post("/v1/_echo", json={})
    assert too_long.status_code == missing.status_code == 400
    assert missing.json()["error"]["details"] == {"fields": ["question"]}


async def test_NFR_SEC_04_malformed_json_is_400_and_does_not_echo_input(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    _add_test_routes(app)
    response = await client.post(
        "/v1/_echo", content=b'{"question": "leaky-value", ', headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 400
    assert "leaky-value" not in response.text
    assert response.json()["error"]["code"] == "validation_error"


async def test_FR_UI_10_message_is_non_technical(app: FastAPI, client: httpx.AsyncClient) -> None:
    _add_test_routes(app)
    response = await client.post("/v1/_echo", json={"question": ""})
    message = response.json()["error"]["message"]
    for technical in ("pydantic", "field required", "string_too_short", "Traceback", "422"):
        assert technical.lower() not in message.lower()


async def test_FR_UI_10_unhandled_exception_has_no_stack_trace(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    _add_test_routes(app)
    response = await client.get("/v1/_boom", headers={"X-Request-ID": "req-500"})
    assert response.status_code == 500
    error = _assert_error_shape(response.json())
    assert error["code"] == "internal_error"
    assert error["message"] == DEFAULT_MESSAGES[ErrorCode.INTERNAL_ERROR]
    assert error["trace_id"] == "req-500"
    for leaked in ("Traceback", "RuntimeError", "hunter2", "secret-internal-detail", "File "):
        assert leaked not in response.text
    assert response.headers["x-request-id"] == "req-500"


async def test_FR_UI_10_unhandled_exception_traceback_is_logged_server_side(
    app: FastAPI, client: httpx.AsyncClient, logs
) -> None:
    _add_test_routes(app)
    await client.get("/v1/_boom", headers={"X-Request-ID": "req-500"})
    errors = [r for r in logs.records() if r["message"] == "unhandled_exception"]
    assert len(errors) == 1
    assert errors[0]["level"] == "ERROR"
    assert errors[0]["request_id"] == "req-500"
    assert "RuntimeError" in errors[0]["exc_info"]
    access = [r for r in logs.records() if r["message"] == "request"]
    assert access[-1]["status"] == 500


async def test_FR_UI_10_api_error_renders_all_fields(app: FastAPI, client: httpx.AsyncClient) -> None:
    _add_test_routes(app)
    response = await client.get("/v1/_api_error")
    assert response.status_code == 429
    assert response.headers["retry-after"] == "17"
    error = _assert_error_shape(response.json())
    assert error == {
        "code": "rate_limited",
        "message": "Slow down.",
        "trace_id": response.headers["x-request-id"],
        "retry_after": 17,
        "details": {"limit": "per_minute"},
    }


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "validation_error"),
        (401, "unauthorized"),
        (403, "forbidden"),
        (404, "not_found"),
        (409, "conflict"),
        (418, "validation_error"),  # any other 4xx
        (429, "rate_limited"),
        (500, "internal_error"),
        (503, "service_unavailable"),
    ],
)
async def test_FR_UI_10_http_exceptions_map_to_contract_codes(
    app: FastAPI, client: httpx.AsyncClient, status: int, code: str
) -> None:
    _add_test_routes(app)
    response = await client.get(f"/v1/_http_error/{status}")
    assert response.status_code == status
    error = _assert_error_shape(response.json())
    assert error["code"] == code
    assert "Technical framework text" not in response.text


def test_FR_UI_10_error_codes_match_contract() -> None:
    assert {c.value for c in ErrorCode} == {
        "validation_error",
        "rate_limited",
        "spend_cap_reached",
        "not_found",
        "unauthorized",
        "forbidden",
        "conflict",
        "run_in_progress",
        "embeddings_incomplete",
        "llm_timeout",
        "llm_unavailable",
        "service_unavailable",
        "internal_error",
    }
    assert set(DEFAULT_MESSAGES) == set(ErrorCode)
