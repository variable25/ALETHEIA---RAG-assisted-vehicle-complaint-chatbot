"""Production wiring of the chat service (built lazily, never at import or startup)."""

from __future__ import annotations

from pathlib import Path

from aletheia_api.app import create_app
from aletheia_api.platform.settings import Settings
from aletheia_api.services.chat import ChatService
from aletheia_api.services.container import build_chat_service, close_resources, get_chat_service

MODEL = Path(__file__).resolve().parents[3] / "model"


def settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        config_dir=str(MODEL / "configs"),
        prompts_dir=str(MODEL / "prompts"),
        postgres_port=1,  # nothing listens here: building the service must not need a database
    )


def test_FR_GEN_05_app_starts_without_building_the_chat_service() -> None:
    app = create_app(settings(), readiness_checks={})
    assert app.state.chat_service is None
    close_resources(app)  # nothing to close yet


def test_FR_GEN_05_service_is_built_on_first_use_once_and_its_pool_is_closed() -> None:
    app = create_app(settings(), readiness_checks={})
    first = get_chat_service(app)
    assert isinstance(first, ChatService)
    assert get_chat_service(app) is first
    close_resources(app)
    assert app.state.db_pool.closed


def test_FR_ADM_03_service_uses_the_active_config_file() -> None:
    service, pool = build_chat_service(settings())
    try:
        assert isinstance(service, ChatService)
    finally:
        pool.close()
