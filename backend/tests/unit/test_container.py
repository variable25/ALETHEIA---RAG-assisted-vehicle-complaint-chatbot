"""Production wiring of the chat service (built lazily, never at import or startup)."""

from __future__ import annotations

from pathlib import Path

from aletheia_api.app import create_app
from aletheia_api.platform.settings import Settings
from aletheia_api.services.chat import ChatService
from aletheia_api.services.container import (
    build_resources,
    close_resources,
    get_chat_service,
    get_conversations_service,
)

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
    assert app.state.services == {}
    assert getattr(app.state, "resources", None) is None
    close_resources(app)  # nothing to close yet


def test_FR_GEN_05_service_is_built_on_first_use_once_and_its_pool_is_closed() -> None:
    app = create_app(settings(), readiness_checks={})
    first = get_chat_service(app)
    assert isinstance(first, ChatService)
    assert get_chat_service(app) is first
    close_resources(app)
    assert app.state.resources.pool.closed


def test_FR_ADM_03_resources_are_built_from_the_active_config_file() -> None:
    resources = build_resources(settings())
    try:
        assert isinstance(resources.services["chat"], ChatService)
        assert set(resources.services) >= {"chat", "conversations"}
    finally:
        resources.pool.close()


def test_FR_UI_07_conversations_service_is_built_from_the_same_resources() -> None:
    app = create_app(settings(), readiness_checks={})
    first = get_conversations_service(app)
    assert get_chat_service(app) is not None
    assert get_conversations_service(app) is first
    close_resources(app)


def test_FR_UI_07_test_overrides_win_over_the_real_services() -> None:
    marker = object()
    app = create_app(settings(), readiness_checks={}, services={"conversations": marker})
    assert get_conversations_service(app) is marker
    assert getattr(app.state, "resources", None) is None  # nothing real was built


def test_NFR_PERF_01_warm_up_loads_the_models_once_and_never_raises() -> None:
    from types import SimpleNamespace

    from aletheia_api.services.container import Resources, warm_up_models

    calls: list[str] = []
    app = SimpleNamespace(
        state=SimpleNamespace(resources=Resources(pool=None, services={}, warm_up=lambda: calls.append("x")))
    )
    warm_up_models(app)  # type: ignore[arg-type]
    assert calls == ["x"]

    def broken() -> None:
        raise RuntimeError("no gpu")

    app.state.resources = Resources(pool=None, services={}, warm_up=broken)
    warm_up_models(app)  # type: ignore[arg-type]  # logged, not raised
