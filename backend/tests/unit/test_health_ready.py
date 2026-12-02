"""FR-OBS-04 (health and readiness), NFR-AVL-02 (DB down => /ready fails), FR-UI-10 (error shape)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import httpx
from aletheia_api.platform.readiness import (
    CheckResult,
    CheckStatus,
    SharedCheck,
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
    assert 1.8 <= elapsed < 4.0  # answered at the 2 s budget, not after the slow check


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


async def test_NFR_AVL_02_ready_shares_in_flight_check() -> None:
    calls = 0
    release = asyncio.Event()

    async def slow_db() -> CheckResult:
        nonlocal calls
        calls += 1
        await release.wait()
        return CheckResult(CheckStatus.OK)

    shared = SharedCheck(slow_db, ttl=0)
    callers = [asyncio.create_task(shared()) for _ in range(25)]
    await asyncio.sleep(0.05)
    release.set()
    results = await asyncio.gather(*callers)
    assert calls == 1  # 25 concurrent /ready calls, one database check
    assert all(r.status is CheckStatus.OK for r in results)


async def test_NFR_AVL_02_ready_result_cached_briefly() -> None:
    calls = 0
    now = 100.0

    async def db() -> CheckResult:
        nonlocal calls
        calls += 1
        return CheckResult(CheckStatus.OK)

    shared = SharedCheck(db, ttl=1.5, clock=lambda: now)
    await shared()
    now += 1.0
    await shared()
    assert calls == 1  # within the ttl
    now += 0.6
    await shared()
    assert calls == 2  # ttl expired: fresh check


async def test_NFR_AVL_02_ready_failure_not_hidden_longer_than_ttl() -> None:
    healthy = False
    now = 0.0

    async def db() -> CheckResult:
        if not healthy:
            raise ConnectionError("down")
        return CheckResult(CheckStatus.OK)

    shared = SharedCheck(db, ttl=1.5, clock=lambda: now)
    assert (await run_checks({"database": shared}))["database"].status is CheckStatus.FAILED
    healthy = True
    assert (await run_checks({"database": shared}))["database"].status is CheckStatus.FAILED  # cached failure
    now += 1.6
    assert (await run_checks({"database": shared}))[
        "database"
    ].status is CheckStatus.OK  # recovered after ttl


async def test_NFR_AVL_02_ready_caller_timeout_does_not_cancel_shared_run() -> None:
    finished = asyncio.Event()

    async def slow_db() -> CheckResult:
        await asyncio.sleep(0.3)
        finished.set()
        return CheckResult(CheckStatus.OK)

    shared = SharedCheck(slow_db, ttl=0)
    results = await run_checks({"database": shared}, budget_seconds=0.05)
    assert results["database"].status is CheckStatus.FAILED
    await asyncio.wait_for(finished.wait(), timeout=2)  # the shared run still completed


async def test_NFR_AVL_02_cancelled_request_cancels_pending_checks() -> None:
    cancelled = asyncio.Event()

    async def hang() -> CheckResult:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return CheckResult(CheckStatus.OK)

    request = asyncio.create_task(run_checks({"database": hang}))
    await asyncio.sleep(0.05)
    request.cancel()
    await asyncio.wait_for(cancelled.wait(), timeout=2)  # no orphan check task left running


async def test_NFR_AVL_02_default_database_check_is_shared(settings: Settings) -> None:
    assert isinstance(default_checks(settings)["database"], SharedCheck)
