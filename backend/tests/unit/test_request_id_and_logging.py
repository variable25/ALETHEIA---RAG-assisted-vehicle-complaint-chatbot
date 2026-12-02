"""FR-OBS-03 (JSON logs with request ID and trace ID) and request-ID propagation."""

from __future__ import annotations

import logging
import re
import uuid

import httpx
import pytest
from aletheia_api.platform.request_id import trace_id_var
from fastapi import FastAPI


async def test_FR_OBS_03_request_id_echoed_and_generated(client: httpx.AsyncClient) -> None:
    echoed = await client.get("/v1/health", headers={"X-Request-ID": "web-req_1.2"})
    assert echoed.headers["x-request-id"] == "web-req_1.2"

    generated = await client.get("/v1/health")
    generated_id = generated.headers["x-request-id"]
    assert uuid.UUID(generated_id).hex == generated_id  # uuid4 hex
    other = await client.get("/v1/health")
    assert other.headers["x-request-id"] != generated_id


@pytest.mark.parametrize("bad", ["has space", "semi;colon", "x" * 65, "new\tline", "ümlaut", "a/b"])
async def test_FR_OBS_03_request_id_invalid_incoming_replaced(client: httpx.AsyncClient, bad: str) -> None:
    response = await client.get("/v1/health", headers={"X-Request-ID": bad.encode("latin-1", "ignore")})
    returned = response.headers["x-request-id"]
    assert returned != bad
    assert re.fullmatch(r"[0-9a-f]{32}", returned)


async def test_FR_OBS_03_request_id_on_error_responses(client: httpx.AsyncClient) -> None:
    for path in ("/v1/nope", "/v1/health"):
        response = await client.get(path, headers={"X-Request-ID": "keep-me"})
        assert response.headers["x-request-id"] == "keep-me"
    method_not_allowed = await client.delete("/v1/health", headers={"X-Request-ID": "keep-me"})
    assert method_not_allowed.headers["x-request-id"] == "keep-me"


async def test_FR_OBS_03_json_log_has_request_id(client: httpx.AsyncClient, logs) -> None:
    await client.get("/v1/health", headers={"X-Request-ID": "req-42"})
    records = logs.records()
    access = [r for r in records if r["message"] == "request"]
    assert len(access) == 1
    record = access[0]
    assert record["request_id"] == "req-42"
    assert record["trace_id"] == ""  # no Langfuse trace yet (BE-03)
    assert record["service"] == "aletheia-api"
    assert record["level"] == "INFO"
    assert record["method"] == "GET"
    assert record["path"] == "/v1/health"
    assert record["status"] == 200
    assert isinstance(record["duration_ms"], int | float)
    # ISO-8601 UTC timestamp
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00", record["timestamp"])


async def test_FR_OBS_03_one_access_line_per_request_with_status(client: httpx.AsyncClient, logs) -> None:
    await client.get("/v1/health")
    await client.get("/v1/nope")
    access = [r for r in logs.records() if r["message"] == "request"]
    assert [r["status"] for r in access] == [200, 404]
    assert access[0]["request_id"] != access[1]["request_id"]


async def test_FR_OBS_03_access_log_omits_query_string(client: httpx.AsyncClient, logs) -> None:
    await client.get("/v1/health?token=super-secret&email=a@b.c")
    assert "super-secret" not in logs.text()
    assert "a@b.c" not in logs.text()
    assert [r["path"] for r in logs.records() if r["message"] == "request"] == ["/v1/health"]


async def test_FR_OBS_03_application_logs_carry_request_id_and_trace_id(
    app: FastAPI, client: httpx.AsyncClient, logs
) -> None:
    app_logger = logging.getLogger("aletheia_api.test")

    @app.get("/v1/_log")
    async def log_route() -> dict[str, str]:
        trace_id_var.set("trace-xyz")
        app_logger.info("hello from a handler")
        return {}

    await client.get("/v1/_log", headers={"X-Request-ID": "req-7"})
    record = next(r for r in logs.records() if r["message"] == "hello from a handler")
    assert record["request_id"] == "req-7"
    assert record["trace_id"] == "trace-xyz"


async def test_FR_OBS_03_ids_do_not_leak_between_requests(client: httpx.AsyncClient, logs) -> None:
    await client.get("/v1/health", headers={"X-Request-ID": "first"})
    logging.getLogger("aletheia_api.test").info("outside any request")
    outside = next(r for r in logs.records() if r["message"] == "outside any request")
    assert outside["request_id"] == ""


async def test_FR_OBS_03_every_line_is_valid_json_and_has_required_fields(
    client: httpx.AsyncClient, logs
) -> None:
    await client.get("/v1/ready")
    for record in logs.records():
        assert {"timestamp", "level", "service", "message", "request_id", "trace_id"} <= set(record)


async def test_FR_OBS_03_log_level_is_configurable(settings, make_app) -> None:
    from aletheia_api.platform.logging import configure_logging

    configure_logging("WARNING", "svc")
    assert logging.getLogger().level == logging.WARNING
    configure_logging("INFO", "svc")
    handlers = [h for h in logging.getLogger().handlers if h.get_name() == "aletheia-json"]
    assert len(handlers) == 1  # idempotent: no duplicate handlers
    for handler in handlers:
        logging.getLogger().removeHandler(handler)
