"""Ingestion-run endpoints: start, list, status and cancel (FR-ADM-02, UC-09)."""

from __future__ import annotations

import datetime
import uuid
from typing import Any

import httpx
import pytest
from aletheia_api.app import create_app
from aletheia_api.platform.admin_auth import COOKIE_NAME, AdminAuth
from aletheia_api.platform.settings import Settings
from aletheia_api.repositories.ingestion_repo import CancelResult
from aletheia_api.retrieval.models import RetrievalError
from aletheia_api.services.ingestion import (
    IngestionService,
    IngestionStartError,
    RunInProgressError,
    to_api_scope,
    to_load_scope,
)
from aletheia_data.ingestion.report import RunReport, report_from_row
from aletheia_data.ingestion.scope import LoadScope
from argon2 import PasswordHasher

PASSWORD = "correct horse battery"
SECRET = "x" * 40
T0 = datetime.datetime(2026, 12, 2, 10, 0, tzinfo=datetime.UTC)


def make_report(
    status: str = "running", scope: dict[str, Any] | None = None, cancel: bool = False
) -> RunReport:
    row = (
        uuid.uuid4(),
        status,
        scope or {"makes": "all_light", "year_from": 2019, "year_to": 2025},
        T0,
        None if status == "running" else T0 + datetime.timedelta(minutes=5),
        {"download": {"state": "running", "progress": 0.4}},
        {"records_inserted": 5, "records_rejected": 1},
        [],
        0,
        0,
        0,
        None,
        T0 if cancel else None,
    )
    return report_from_row(row, T0 + datetime.timedelta(minutes=1))


class FakeRepo:
    def __init__(self) -> None:
        self.reports: list[RunReport] = []
        self.running_calls = 0
        self.show_after = 0  # the run appears after this many running_id calls
        self.fail = False
        self.cancel_result: CancelResult = "requested"

    def _check(self) -> None:
        if self.fail:
            raise RetrievalError("down")

    def list(self, limit: int = 20) -> list[RunReport]:
        self._check()
        return self.reports[:limit]

    def get(self, run_id: uuid.UUID) -> RunReport | None:
        self._check()
        return next((r for r in self.reports if r.id == run_id), None)

    def running_id(self) -> uuid.UUID | None:
        self._check()
        self.running_calls += 1
        running = [r for r in self.reports if r.status == "running"]
        return running[0].id if running and self.running_calls > self.show_after else None

    def request_cancel(self, run_id: uuid.UUID) -> CancelResult:
        self._check()
        return self.cancel_result


class FakeJob:
    def __init__(self, code: int | None = None) -> None:
        self.code = code

    def returncode(self) -> int | None:
        return self.code


class FakeLauncher:
    def __init__(self, repo: FakeRepo, report: RunReport | None = None, code: int | None = None) -> None:
        self.repo, self.report, self.code = repo, report, code
        self.scopes: list[LoadScope] = []

    def start(self, scope: LoadScope) -> FakeJob:
        self.scopes.append(scope)
        if self.report is not None:
            self.repo.reports.insert(0, self.report)
        return FakeJob(self.code)


def service(repo: FakeRepo, launcher: FakeLauncher, wait_s: float = 5.0) -> IngestionService:
    ticks = iter(range(10_000))

    def clock() -> float:
        return float(next(ticks))

    return IngestionService(repo, launcher, sleep=lambda _s: None, clock=clock, wait_s=wait_s)  # type: ignore[arg-type]


# --- scope ------------------------------------------------------------------------------------


def test_FR_ADM_02_scope_names_are_mapped_between_contract_and_job() -> None:
    assert to_load_scope(None, None, None).makes == "all_light"
    assert to_load_scope("all_light_vehicles", 2020, 2021).year_from == 2020
    assert to_load_scope(["ford", "Tesla"], None, None).makes == ["FORD", "TESLA"]
    assert to_api_scope({"makes": "all_light", "year_from": 2019})["makes"] == "all_light_vehicles"
    assert to_api_scope({"makes": ["FORD"]})["makes"] == ["FORD"]
    with pytest.raises(ValueError):
        to_load_scope("some", None, None)
    with pytest.raises(ValueError):
        to_load_scope(["ford"], 2025, 2020)


# --- service ----------------------------------------------------------------------------------


def test_FR_ADM_02_start_returns_the_new_run_once_it_exists() -> None:
    repo = FakeRepo()
    report = make_report()
    launcher = FakeLauncher(repo, report)
    repo.show_after = 3
    result = service(repo, launcher).start(LoadScope())
    assert result.id == report.id and launcher.scopes == [LoadScope()]


def test_FR_ADM_02_start_refuses_while_a_run_is_active_and_does_not_start_the_job() -> None:
    repo = FakeRepo()
    repo.reports.append(make_report())
    launcher = FakeLauncher(repo)
    with pytest.raises(RunInProgressError):
        service(repo, launcher).start(LoadScope())
    assert launcher.scopes == []


def test_FR_ADM_02_a_job_that_loses_the_race_reports_a_run_in_progress() -> None:
    repo = FakeRepo()
    with pytest.raises(RunInProgressError):
        service(repo, FakeLauncher(repo, code=2)).start(LoadScope())


def test_FR_ADM_02_a_job_that_crashes_or_hangs_is_a_start_error() -> None:
    repo = FakeRepo()
    with pytest.raises(IngestionStartError):
        service(repo, FakeLauncher(repo, code=1)).start(LoadScope())
    with pytest.raises(IngestionStartError):
        service(repo, FakeLauncher(repo, code=None), wait_s=3.0).start(LoadScope())


def test_FR_ADM_02_a_job_that_finished_at_once_returns_its_run() -> None:
    repo = FakeRepo()
    done = make_report("no_change")
    result = service(repo, FakeLauncher(repo, done, code=0)).start(LoadScope())
    assert result.id == done.id and result.status == "no_change"


# --- HTTP -------------------------------------------------------------------------------------


class NoAttempts:
    def failures_since(self, ip_hash: str, since: Any) -> list[Any]:
        return []

    def record(self, ip_hash: str, success: bool) -> None:
        return None


def make_client(repo: FakeRepo, launcher: FakeLauncher) -> tuple[httpx.AsyncClient, dict[str, str]]:
    hasher = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1)
    auth = AdminAuth(NoAttempts(), "admin", hasher.hash(PASSWORD), SECRET)
    token = auth.login("admin", PASSWORD, "1.2.3.4")
    app = create_app(
        Settings(_env_file=None),  # type: ignore[call-arg]
        readiness_checks={},
        services={"ingestion": service(repo, launcher), "admin_auth": auth},
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
    )
    return client, {"cookie": f"{COOKIE_NAME}={token}"}


async def test_FR_ADM_02_endpoints_need_the_admin_cookie() -> None:
    repo = FakeRepo()
    client, _ = make_client(repo, FakeLauncher(repo))
    rid = uuid.uuid4()
    async with client:
        responses = [
            await client.get("/v1/admin/ingestion-runs"),
            await client.post("/v1/admin/ingestion-runs", json={}),
            await client.get(f"/v1/admin/ingestion-runs/{rid}"),
            await client.post(f"/v1/admin/ingestion-runs/{rid}/cancel"),
        ]
    assert [r.status_code for r in responses] == [401, 401, 401, 401]


async def test_FR_ADM_02_list_and_get_return_the_contract_shape() -> None:
    repo = FakeRepo()
    run = make_report()
    repo.reports = [run, make_report("success", {"makes": ["FORD"], "year_from": 2020, "year_to": 2021})]
    client, headers = make_client(repo, FakeLauncher(repo))
    async with client:
        listed = await client.get("/v1/admin/ingestion-runs", headers=headers)
        one = await client.get(f"/v1/admin/ingestion-runs/{run.id}", headers=headers)
        missing = await client.get(f"/v1/admin/ingestion-runs/{uuid.uuid4()}", headers=headers)
        bad = await client.get("/v1/admin/ingestion-runs/not-a-uuid", headers=headers)
    assert listed.status_code == 200 and len(listed.json()) == 2
    body = one.json()
    assert body["status"] == "running" and body["scope"]["makes"] == "all_light_vehicles"
    assert body["current_stage"] == "download" and body["counts"]["read"] == 6
    assert {"id", "started_at", "stages", "counts", "unmapped_components", "cost_eur"} <= set(body)
    names = [s["name"] for s in body["stages"]]
    assert names == ["download", "parse", "normalise", "chunk", "embed", "index"]
    assert missing.status_code == 404 and bad.status_code == 400
    assert listed.json()[1]["scope"]["makes"] == ["FORD"]


async def test_FR_ADM_02_post_starts_a_run_with_202_and_409_when_one_is_active() -> None:
    repo = FakeRepo()
    launcher = FakeLauncher(repo, make_report())
    client, headers = make_client(repo, launcher)
    async with client:
        started = await client.post(
            "/v1/admin/ingestion-runs",
            json={"makes": ["ford"], "year_from": 2020, "year_to": 2021},
            headers=headers,
        )
        again = await client.post("/v1/admin/ingestion-runs", json={}, headers=headers)
    assert started.status_code == 202 and started.json()["status"] == "running"
    assert launcher.scopes[0].makes == ["FORD"] and launcher.scopes[0].year_to == 2021
    assert again.status_code == 409 and again.json()["error"]["code"] == "run_in_progress"
    assert len(launcher.scopes) == 1


async def test_FR_ADM_02_post_without_body_uses_the_default_scope_and_rejects_bad_input() -> None:
    repo = FakeRepo()
    launcher = FakeLauncher(repo, make_report())
    client, headers = make_client(repo, launcher)
    async with client:
        years = {"year_from": 2025, "year_to": 2020}
        bad_years = await client.post("/v1/admin/ingestion-runs", json=years, headers=headers)
        bad_key = await client.post("/v1/admin/ingestion-runs", json={"nope": 1}, headers=headers)
        bad_makes = await client.post(
            "/v1/admin/ingestion-runs", json={"makes": "everything"}, headers=headers
        )
        empty = await client.post("/v1/admin/ingestion-runs", headers=headers)
    assert (bad_years.status_code, bad_key.status_code, bad_makes.status_code) == (400, 400, 400)
    assert empty.status_code == 202 and launcher.scopes == [LoadScope()]


async def test_FR_ADM_02_cancel_sets_the_request_and_never_the_status() -> None:
    repo = FakeRepo()
    run = make_report(cancel=True)
    repo.reports = [run]
    client, headers = make_client(repo, FakeLauncher(repo))
    async with client:
        ok = await client.post(f"/v1/admin/ingestion-runs/{run.id}/cancel", headers=headers)
        repo.cancel_result = "not_running"
        conflict = await client.post(f"/v1/admin/ingestion-runs/{run.id}/cancel", headers=headers)
        repo.cancel_result = "missing"
        missing = await client.post(f"/v1/admin/ingestion-runs/{uuid.uuid4()}/cancel", headers=headers)
    assert ok.status_code == 202 and ok.json()["status"] == "running"
    assert ok.json()["cancel_requested"] is True
    assert conflict.status_code == 409 and missing.status_code == 404


async def test_FR_ADM_02_database_down_is_a_503() -> None:
    repo = FakeRepo()
    repo.fail = True
    client, headers = make_client(repo, FakeLauncher(repo))
    async with client:
        listed = await client.get("/v1/admin/ingestion-runs", headers=headers)
        started = await client.post("/v1/admin/ingestion-runs", json={}, headers=headers)
    assert listed.status_code == 503 and started.status_code == 503
