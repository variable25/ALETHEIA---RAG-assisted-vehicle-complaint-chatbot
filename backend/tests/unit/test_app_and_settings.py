"""OpenAPI exposure, settings (NFR-SEC-01) and app factory."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from aletheia_api.platform.settings import API_DB_ROLE, Settings, get_settings


async def test_FR_OBS_04_openapi_lists_health_and_ready(client: httpx.AsyncClient) -> None:
    response = await client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()
    assert "get" in spec["paths"]["/v1/health"]
    ready = spec["paths"]["/v1/ready"]["get"]
    assert set(ready["responses"]) == {"200", "503"}
    assert ready["tags"] == ["ops"]
    assert spec["paths"]["/v1/health"]["get"]["summary"] == "Process alive (FR-OBS-04)"
    assert "Error" in spec["components"]["schemas"]
    assert spec["components"]["schemas"]["Error"]["required"] == ["error"]


async def test_FR_OBS_04_interactive_docs_are_disabled(client: httpx.AsyncClient) -> None:
    assert (await client.get("/docs")).status_code == 404
    assert (await client.get("/redoc")).status_code == 404


def test_NFR_SEC_01_settings_need_no_env_file() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.service_name == "aletheia-api"
    assert settings.log_level == "INFO"
    assert settings.postgres_db == "aletheia"


def test_NFR_SEC_01_settings_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_HOST", "db.internal")
    monkeypatch.setenv("POSTGRES_PORT", "6543")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("SERVICE_NAME", "svc")
    monkeypatch.setenv("ACTIVE_CONFIG", "x.v2")
    monkeypatch.setenv("SOMETHING_ELSE", "ignored")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (settings.postgres_host, settings.postgres_port) == ("db.internal", 6543)
    assert (settings.log_level, settings.service_name, settings.active_config) == ("DEBUG", "svc", "x.v2")


def test_NFR_SEC_01_secrets_are_not_exposed_in_repr() -> None:
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, aletheia_api_db_password="pw-secret", session_secret="sess-secret"
    )
    assert "pw-secret" not in repr(settings)
    assert "pw-secret" not in str(settings)
    assert "sess-secret" not in repr(settings.model_dump())


def test_NFR_SEC_01_dsn_uses_api_role_not_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_USER", "aletheia_owner")
    monkeypatch.setenv("POSTGRES_PASSWORD", "owner-pw")
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, postgres_host="h", postgres_port=5433, aletheia_api_db_password="api pw"
    )
    dsn = settings.database_dsn(connect_timeout=2)
    assert f"user={API_DB_ROLE}" in dsn
    assert "aletheia_owner" not in dsn
    assert "owner-pw" not in dsn
    assert "host=h" in dsn
    assert "port=5433" in dsn
    assert "connect_timeout=2" in dsn
    assert "password='api pw'" in dsn


def test_NFR_SEC_01_dsn_without_password_omits_it() -> None:
    assert "password" not in Settings(_env_file=None).database_dsn()  # type: ignore[call-arg]


def test_NFR_SEC_01_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    assert get_settings() is get_settings()
    get_settings.cache_clear()


def test_FR_ADM_04_default_active_config_names_a_config_file_that_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ACTIVE_CONFIG", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.active_config == "hybrid-rerank.v6"
    configs = Path(__file__).resolve().parents[3] / "model" / "configs"
    assert (configs / f"{settings.active_config}.yaml").is_file()
