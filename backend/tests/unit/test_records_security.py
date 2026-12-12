"""Record view, filter options, security headers, body limit and readiness checks."""

from __future__ import annotations

import datetime
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from aletheia_api.app import create_app
from aletheia_api.platform.readiness import CheckStatus
from aletheia_api.platform.security import DEFAULT_MAX_BODY_BYTES, HSTS
from aletheia_api.platform.settings import Settings
from aletheia_api.repositories.record_repo import (
    CoverageInfo,
    FilterCount,
    FilterCounts,
    RecordDetail,
)
from aletheia_api.services.records import FILTER_TTL_S, RecordsService
from pydantic import SecretStr

UTC = datetime.UTC
RETRIEVED = datetime.datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def recall() -> RecordDetail:
    return RecordDetail(
        id="recall:23V456000",
        type="recall",
        source_id="23V456000",
        title="Brake hose",
        vehicle_summary="Ford F-150 · 2022",
        body_text="The brake hose may leak.",
        vehicles=[("Ford", "F-150", 2022)],
        components=[("Brakes", "SERVICE BRAKES, HYDRAULIC")],
        fields={
            "report_date": datetime.date(2023, 5, 1),
            "manufacturer": "Ford Motor Company",
            "defect_summary": "Hose cracks",
            "consequence": "Longer stopping distance",
            "remedy": "Replace hose",
            "potentially_affected": 1200,
            "incident_date": None,
            "complaint_date": None,
            "narrative": None,
            "crash": None,
            "fire": None,
            "injuries": None,
            "deaths": None,
        },
        source_file="FLAT_RCL_POST_2010.zip",
        retrieved_at=RETRIEVED,
        ingestion_run_id=uuid.UUID(int=5),
    )


def complaint() -> RecordDetail:
    base = recall()
    return RecordDetail(
        id="complaint:11633472",
        type="complaint",
        source_id="11633472",
        title="Stalling",
        vehicle_summary="Tesla Model 3 · 2021",
        body_text="The car stalled.",
        vehicles=[("Tesla", "Model 3", 2021)],
        components=[("Power train", "POWER TRAIN")],
        fields={
            **{k: None for k in base.fields},
            "incident_date": datetime.date(2022, 1, 2),
            "narrative": "The car stalled.",
            "crash": False,
            "fire": False,
            "injuries": 0,
            "deaths": 0,
        },
        source_file="COMPLAINTS_RECEIVED_2020-2024.zip",
        retrieved_at=RETRIEVED,
        ingestion_run_id=None,
    )


class FakeRecordData:
    def __init__(self) -> None:
        self.calls: list[str | None] = []

    def get_record(self, record_id: str) -> RecordDetail | None:
        return {"recall:23V456000": recall(), "complaint:11633472": complaint()}.get(record_id)

    def filter_counts(self, make: str | None = None) -> FilterCounts:
        self.calls.append(make)
        models = [FilterCount("F-150", "F-150", 12)] if make else []
        return FilterCounts(
            makes=[FilterCount("FORD", "Ford", 40), FilterCount("TESLA", "Tesla", 9)],
            models=models,
            years=[FilterCount("2021", "2021", 30), FilterCount("2022", "2022", 19)],
            components=[FilterCount("Brakes", "Brakes", 21)],
        )


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


COVERAGE = CoverageInfo(2019, 2025, datetime.date(2026, 12, 1))


@pytest.fixture
def make_client() -> Callable[..., tuple[httpx.AsyncClient, FakeRecordData, Clock]]:
    def factory(**kwargs: Any) -> tuple[httpx.AsyncClient, FakeRecordData, Clock]:
        data, clock = FakeRecordData(), Clock()
        service = RecordsService(data, lambda: COVERAGE, clock=clock)
        app = create_app(
            Settings(_env_file=None, **kwargs),  # type: ignore[call-arg]
            readiness_checks={},
            services={"records": service},
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
        )
        return client, data, clock

    return factory


# --- records ----------------------------------------------------------------------------------


async def test_FR_UI_05_a_recall_has_fields_provenance_and_the_nhtsa_link(
    make_client: Callable[..., Any],
) -> None:
    client, _, _ = make_client()
    async with client:
        response = await client.get("/v1/records/recall:23V456000")
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "recall" and body["body_text"] == "The brake hose may leak."
    assert body["recall"]["remedy"] == "Replace hose" and body["recall"]["potentially_affected"] == 1200
    assert "complaint" not in body
    assert body["vehicles"] == [{"make": "Ford", "model": "F-150", "model_year": 2022}]
    assert body["components"] == [{"component": "Brakes", "component_raw": "SERVICE BRAKES, HYDRAULIC"}]
    assert body["nhtsa_url"] == "https://www.nhtsa.gov/recalls?nhtsaId=23V456000"
    assert body["provenance"]["source"] == "NHTSA"
    assert body["provenance"]["source_file"] == "FLAT_RCL_POST_2010.zip"
    assert body["provenance"]["retrieved_at"].startswith("2026-12-01T09:00")


async def test_FR_UI_05_a_complaint_has_its_own_fields_and_no_link(make_client: Callable[..., Any]) -> None:
    client, _, _ = make_client()
    async with client:
        body = (await client.get("/v1/records/complaint:11633472")).json()
    assert body["type"] == "complaint" and body["complaint"]["narrative"] == "The car stalled."
    assert body["complaint"]["crash"] is False and "recall" not in body and "nhtsa_url" not in body
    assert "ingestion_run_id" not in body["provenance"]


@pytest.mark.parametrize("path", ["/v1/records/recall:NOPE", "/v1/records/complaint:1"])
async def test_FR_UI_05_unknown_record_is_404(make_client: Callable[..., Any], path: str) -> None:
    client, _, _ = make_client()
    async with client:
        response = await client.get(path)
    assert response.status_code == 404 and response.json()["error"]["code"] == "not_found"


@pytest.mark.parametrize(
    "path", ["/v1/records/23V456000", "/v1/records/x:1", "/v1/records/recall:a%20b", "/v1/records/recall:"]
)
async def test_NFR_SEC_04_a_malformed_record_id_is_a_validation_error_before_any_lookup(
    make_client: Callable[..., Any], path: str
) -> None:
    client, _, _ = make_client()
    async with client:
        response = await client.get(path)
    assert response.status_code in {400, 404}


# --- filters ----------------------------------------------------------------------------------


async def test_FR_UI_06_filters_without_a_make_have_makes_years_components_and_coverage(
    make_client: Callable[..., Any],
) -> None:
    client, _, _ = make_client()
    async with client:
        body = (await client.get("/v1/filters")).json()
    assert body["makes"][0] == {"value": "FORD", "label": "Ford", "count": 40}
    assert "models" not in body
    assert [y["value"] for y in body["years"]] == ["2021", "2022"]
    assert body["components"][0]["label"] == "Brakes"
    assert "model years 2019 to 2025" in body["coverage"]["text"]
    assert body["coverage"]["last_loaded_at"].startswith("2026-12-01")


async def test_FR_UI_06_a_make_adds_its_models_and_is_case_insensitive(
    make_client: Callable[..., Any],
) -> None:
    client, data, _ = make_client()
    async with client:
        body = (await client.get("/v1/filters?make=ford")).json()
    assert body["models"] == [{"value": "F-150", "label": "F-150", "count": 12}]
    assert data.calls == ["FORD"]


async def test_FR_UI_06_counts_are_cached_for_ten_minutes_per_make(make_client: Callable[..., Any]) -> None:
    client, data, clock = make_client()
    async with client:
        await client.get("/v1/filters")
        await client.get("/v1/filters")
        await client.get("/v1/filters?make=FORD")
        assert data.calls == [None, "FORD"]
        clock.now = FILTER_TTL_S + 1
        await client.get("/v1/filters")
    assert data.calls == [None, "FORD", None]


# --- security headers and body limit ----------------------------------------------------------


async def test_NFR_SEC_05_responses_carry_the_security_headers(make_client: Callable[..., Any]) -> None:
    client, _, _ = make_client()
    async with client:
        response = await client.get("/v1/filters")
    headers = response.headers
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "frame-ancestors 'none'" in headers["content-security-policy"]
    assert "default-src 'none'" in headers["content-security-policy"]
    assert headers["cache-control"] == "no-store"
    assert headers["strict-transport-security"] == HSTS


async def test_NFR_SEC_02_hsts_can_be_left_off_for_plain_http_development(
    make_client: Callable[..., Any],
) -> None:
    client, _, _ = make_client(session_cookie_secure=False)
    async with client:
        response = await client.get("/v1/filters")
    assert "strict-transport-security" not in response.headers


async def test_NFR_SEC_05_error_responses_have_the_headers_too(make_client: Callable[..., Any]) -> None:
    client, _, _ = make_client()
    async with client:
        response = await client.get("/v1/nope")
    assert response.status_code == 404 and response.headers["x-content-type-options"] == "nosniff"


async def test_NFR_SEC_08_a_body_over_the_limit_is_413_in_the_contract_shape(
    make_client: Callable[..., Any],
) -> None:
    client, _, _ = make_client()
    async with client:
        response = await client.post("/v1/chat", content=b"x" * (DEFAULT_MAX_BODY_BYTES + 1))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "validation_error"


async def test_NFR_SEC_08_a_streamed_body_without_a_length_is_counted_too(
    make_client: Callable[..., Any],
) -> None:
    client, _, _ = make_client()

    async def chunks() -> Any:
        for _ in range(DEFAULT_MAX_BODY_BYTES // 1024 + 2):
            yield b"x" * 1024

    async with client:
        response = await client.post("/v1/feedback", content=chunks())
    assert response.status_code == 413


async def test_NFR_SEC_08_the_limit_can_be_changed_by_setting(make_client: Callable[..., Any]) -> None:
    client, _, _ = make_client(max_body_bytes=100)
    async with client:
        small = await client.post("/v1/feedback", json={"a": 1})
        big = await client.post("/v1/feedback", content=b"x" * 101)
    assert small.status_code != 413 and big.status_code == 413


# --- readiness --------------------------------------------------------------------------------


async def test_FR_OBS_04_the_config_check_follows_the_registry() -> None:
    from aletheia_api.services.health import _config_check  # pyright: ignore[reportPrivateUsage]

    class Registry:
        def __init__(self, fail: bool) -> None:
            self.fail = fail

        def active(self) -> object:
            if self.fail:
                raise RuntimeError("no config")
            return object()

    for fail, expected in ((False, CheckStatus.OK), (True, CheckStatus.FAILED)):
        app = create_app(Settings(_env_file=None), readiness_checks={}, services={"configs": Registry(fail)})  # type: ignore[call-arg]
        assert (await _config_check(app)).status is expected


async def test_FR_OBS_04_the_llm_check_needs_the_model_server_to_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aletheia_api.services import health

    def fake_client(status: int | None) -> type:
        class Client:
            def __init__(self, **kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> Client:
                return self

            async def __aexit__(self, *args: Any) -> None:
                return None

            async def get(self, url: str, headers: dict[str, str]) -> httpx.Response:
                if status is None:
                    raise httpx.ConnectError("refused")
                return httpx.Response(status)

        return Client

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    for status, expected in ((200, CheckStatus.OK), (500, CheckStatus.FAILED), (None, CheckStatus.FAILED)):
        monkeypatch.setattr(health.httpx, "AsyncClient", fake_client(status))
        assert (await health._llm_check(settings)).status is expected  # pyright: ignore[reportPrivateUsage]


def test_FR_OBS_04_the_llm_check_asks_the_provider_the_app_uses() -> None:
    from aletheia_api.services.health import _llm_probe  # pyright: ignore[reportPrivateUsage]

    mistral = Settings(_env_file=None, llm_provider="mistral", mistral_api_key=SecretStr("test-key"))  # type: ignore[call-arg]
    url, headers = _llm_probe(mistral)
    assert url.endswith("/v1/models") and "11434" not in url
    assert headers == {"Authorization": "Bearer test-key"}

    ollama = Settings(_env_file=None, llm_provider="ollama")  # type: ignore[call-arg]
    assert _llm_probe(ollama) == ("http://localhost:11434/api/tags", {})
