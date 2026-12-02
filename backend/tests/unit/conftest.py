"""Shared fixtures: an app with fake readiness checks and a JSON log capture."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import httpx
import pytest
from aletheia_api.app import create_app
from aletheia_api.platform.logging import configure_logging
from aletheia_api.platform.readiness import CheckResult, CheckStatus, ReadinessChecks
from aletheia_api.platform.settings import Settings
from fastapi import FastAPI


async def ok_check() -> CheckResult:
    return CheckResult(CheckStatus.OK)


async def skipped_check() -> CheckResult:
    return CheckResult(CheckStatus.SKIPPED)


def good_checks() -> ReadinessChecks:
    return {"database": ok_check, "config": skipped_check, "llm": skipped_check}


@pytest.fixture(autouse=True)
def _isolated_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings read the process environment; CI sets some of these variables, so clear them."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, log_level="INFO")  # type: ignore[call-arg]


@pytest.fixture
def make_app(settings: Settings) -> Callable[..., FastAPI]:
    def factory(readiness_checks: ReadinessChecks | None = None) -> FastAPI:
        return create_app(settings, readiness_checks if readiness_checks is not None else good_checks())

    return factory


@pytest.fixture
def app(make_app: Callable[..., FastAPI]) -> FastAPI:
    return make_app()


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    # raise_app_exceptions=False: unhandled errors must come back as HTTP 500, not as a Python exception.
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


class LogCapture:
    """Reads the JSON lines written by the app's logging handler."""

    def __init__(self, stream: io.StringIO) -> None:
        self._stream = stream

    def records(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self._stream.getvalue().splitlines() if line.strip()]

    def text(self) -> str:
        return self._stream.getvalue()


@pytest.fixture
def logs(app: FastAPI, settings: Settings) -> Iterator[LogCapture]:
    """Re-point the JSON log handler at an in-memory stream (after ``app`` has configured logging)."""
    stream = io.StringIO()
    configure_logging(settings.log_level, settings.service_name, stream=stream)
    yield LogCapture(stream)
    root = logging.getLogger()
    for handler in [h for h in root.handlers if h.get_name() == "aletheia-json"]:
        root.removeHandler(handler)
