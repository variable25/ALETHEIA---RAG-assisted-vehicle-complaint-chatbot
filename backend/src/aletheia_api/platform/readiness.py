"""Readiness checks behind ``GET /v1/ready`` (FR-OBS-04, NFR-AVL-02).

Each check is an async callable returning a ``CheckResult``. The route receives them through
``app.state`` so tests inject fakes (CI has Postgres but not the ``aletheia_api`` role).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum

import psycopg

from aletheia_api.platform.settings import Settings

logger = logging.getLogger(__name__)

# The whole /ready call, not per check: the platform probe must get an answer quickly.
READINESS_BUDGET_SECONDS = 2.0
DB_CONNECT_TIMEOUT_SECONDS = 2


class CheckStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    SKIPPED = "skipped"  # not implemented yet; does not block readiness


@dataclass(frozen=True)
class CheckResult:
    status: CheckStatus


ReadinessCheck = Callable[[], Awaitable[CheckResult]]
ReadinessChecks = Mapping[str, ReadinessCheck]


def _select_one(dsn: str) -> None:
    with psycopg.connect(dsn) as conn:
        conn.execute("SELECT 1")


def make_database_check(settings: Settings) -> ReadinessCheck:
    """Connect as role ``aletheia_api`` and run ``SELECT 1``.

    Uses a plain (sync) psycopg connection in a worker thread rather than ``AsyncConnection``:
    psycopg's async mode cannot run on the ProactorEventLoop that asyncio uses by default on
    Windows (local development), and a thread works on every loop. ``connect_timeout`` and
    ``statement_timeout`` bound the thread even if the caller stops waiting at the 2 s budget.
    """

    async def check() -> CheckResult:
        dsn = settings.database_dsn(
            connect_timeout=DB_CONNECT_TIMEOUT_SECONDS,
            options=f"-c statement_timeout={DB_CONNECT_TIMEOUT_SECONDS * 1000}",
        )
        await asyncio.to_thread(_select_one, dsn)
        return CheckResult(CheckStatus.OK)

    return check


async def check_config() -> CheckResult:
    # TODO(BE-16): active config loaded (the config registry does not exist yet).
    return CheckResult(CheckStatus.SKIPPED)


async def check_llm() -> CheckResult:
    # TODO(BE-03/BE-08): LLM provider reachable within 2 s (LLMClient does not exist yet).
    return CheckResult(CheckStatus.SKIPPED)


def default_checks(settings: Settings) -> dict[str, ReadinessCheck]:
    return {
        "database": make_database_check(settings),
        "config": check_config,
        "llm": check_llm,
    }


async def _run_one(name: str, check: ReadinessCheck) -> CheckResult:
    try:
        return await check()
    except Exception as exc:
        # Class name only: driver messages can contain host and user names.
        logger.warning("readiness_check_failed", extra={"check": name, "reason": type(exc).__name__})
        return CheckResult(CheckStatus.FAILED)


async def run_checks(
    checks: ReadinessChecks, budget_seconds: float = READINESS_BUDGET_SECONDS
) -> dict[str, CheckResult]:
    """Run all checks concurrently. Any check still running when the budget ends counts as failed."""
    tasks = {name: asyncio.create_task(_run_one(name, check)) for name, check in checks.items()}
    if tasks:
        await asyncio.wait(tasks.values(), timeout=budget_seconds)
    results: dict[str, CheckResult] = {}
    for name, task in tasks.items():
        if task.done():
            results[name] = task.result()
        else:
            task.cancel()
            logger.warning("readiness_check_failed", extra={"check": name, "reason": "timeout"})
            results[name] = CheckResult(CheckStatus.FAILED)
    return results
