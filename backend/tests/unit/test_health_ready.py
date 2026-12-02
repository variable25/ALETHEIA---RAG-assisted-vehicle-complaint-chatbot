"""FR-OBS-04 (health and readiness), NFR-AVL-02 (DB down => /ready fails), FR-UI-10 (error shape)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import httpx
from aletheia_api.platform.readiness import (
    CheckResult,
    CheckStatus,
    check_config,
    check_llm,
    default_checks,
    make_database_check,
    run_checks,
)
from aletheia_api.platform.settings import Settings
from fastapi import FastAPI


async def ok_check() -> CheckResult:
    return CheckResult(CheckStatus.OK)


async def skipped_check() -> CheckResult:
    return CheckResult(CheckStatus.SKIPPED)


async def test_FR_OBS_04_health_ok(client: httpx.AsyncClient) -> None:
    response = await client.get("/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_FR_OBS_04_health_needs_no_dependencies(make_app: Callable[..., FastAPI]) -> None:
    async def broken() -> CheckResult:
        raise RuntimeError("database is down")

    app = make_app({"database": broken})
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        assert (await c.get("/v1/health")).status_code == 200


async def test_FR_OBS_04_ready_200_when_checks_pass(client: httpx.AsyncClient) -> None:
    response = await client.get("/v1/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {"database": "ok", "config": "skipped", "llm": "skipped"},
    }


async def test_FR_OBS_04_ready_503_when_db_down(make_app: Callable[..., FastAPI]) -> None:
    async def db_down() -> CheckResult:
        raise ConnectionError("could not connect to server: secret-host:5432")

    app = make_app({"database": db_down, "config": skipped_check, "llm": skipped_check})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        response = await c.get("/v1/ready", headers={"X-Request-ID": "probe-1"})
    assert response.status_code == 503  # NFR-AVL-02
    error = response.json()["error"]
    assert error["code"] == "service_unavailable"
    assert error["trace_id"] == "probe-1"
    assert error["details"] == {"checks": {"database": "failed", "config": "skipped", "llm": "skipped"}}
    assert "secret-host" not in response.text  # driver text never reaches the client


async def test_FR_OBS_04_ready_503_when_check_reports_failed(make_app: Callable[..., FastAPI]) -> None:
    async def failed() -> CheckResult:
        return CheckResult(CheckStatus.FAILED)

    app = make_app({"database": ok_check, "llm": failed})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        response = await c.get("/v1/ready")
    assert response.status_code == 503
    assert response.json()["error"]["details"]["checks"] == {"database": "ok", "llm": "failed"}


async def test_FR_OBS_04_ready_2s_budget_slow_check_gives_503(make_app: Callable[..., FastAPI]) -> None:
    async def slow() -> CheckResult:
        await asyncio.sleep(30)
        return CheckResult(CheckStatus.OK)

    app = make_app({"database": slow, "config": skipped_check})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        started = time.perf_counter()
        response = await c.get("/v1/ready")
        elapsed = time.perf_counter() - started
    assert response.status_code == 503
    assert response.json()["error"]["details"]["checks"]["database"] == "failed"
    assert 1.8 <= elapsed < 3.0  # answered at the 2 s budget, not after the slow check


async def test_FR_OBS_04_default_budget_is_two_seconds() -> None:
    from aletheia_api.platform.readiness import READINESS_BUDGET_SECONDS

    assert READINESS_BUDGET_SECONDS == 2.0


async def test_FR_OBS_04_checks_run_concurrently() -> None:
    async def sleeper() -> CheckResult:
        await asyncio.sleep(0.3)
        return CheckResult(CheckStatus.OK)

    started = time.perf_counter()
    results = await run_checks({"a": sleeper, "b": sleeper, "c": sleeper}, budget_seconds=2.0)
    assert time.perf_counter() - started < 0.8
    assert all(r.status is CheckStatus.OK for r in results.values())


async def test_FR_OBS_04_run_checks_empty() -> None:
    assert await run_checks({}) == {}


async def test_FR_OBS_04_config_and_llm_checks_are_skipped_stubs() -> None:
    assert (await check_config()).status is CheckStatus.SKIPPED
    assert (await check_llm()).status is CheckStatus.SKIPPED


async def test_FR_OBS_04_default_checks_cover_db_config_llm(settings: Settings) -> None:
    assert set(default_checks(settings)) == {"database", "config", "llm"}


async def test_NFR_AVL_02_database_check_fails_when_unreachable() -> None:
    # Port 1 refuses connections immediately; the check must raise, run_checks must turn it into FAILED.
    unreachable = Settings(_env_file=None, postgres_host="127.0.0.1", postgres_port=1)  # type: ignore[call-arg]
    results = await run_checks({"database": make_database_check(unreachable)})
    assert results["database"].status is CheckStatus.FAILED
