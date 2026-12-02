"""Config files, database mirror, listing and activation (FR-ADM-03, FR-ADM-04; D-18)."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from aletheia_api.app import create_app
from aletheia_api.platform.admin_auth import COOKIE_NAME, AdminAuth
from aletheia_api.platform.settings import Settings
from aletheia_api.repositories.config_repo import ConfigRow
from aletheia_api.retrieval.models import RetrievalError
from aletheia_api.services.configs import (
    ACTIVE_TTL_S,
    ConfigNotFoundError,
    ConfigRegistry,
    EmbeddingsIncompleteError,
)
from argon2 import PasswordHasher

MODEL_CONFIGS = Path(__file__).resolve().parents[3] / "model" / "configs"


def config_yaml(name: str = "demo", version: int = 1, **extra: Any) -> str:
    data: dict[str, Any] = {
        "name": name,
        "version": version,
        "prompt_versions": {"answer": "v1"},
        "retrieval_mode": "hybrid",
        **extra,
    }
    return yaml.safe_dump(data)


class FakeRepo:
    def __init__(self) -> None:
        self.stored: dict[str, ConfigRow] = {}
        self.complete = True
        self.fail = False
        self.eval_runs: dict[str, int] = {}
        self.embeddings_calls = 0

    def rows(self) -> list[ConfigRow]:
        if self.fail:
            raise RetrievalError("down")
        return sorted(self.stored.values(), key=lambda r: (r.name, r.version))

    def insert(self, name: str, version: int, settings: dict[str, Any], file_path: str, sha256: str) -> None:
        key = f"{name}.v{version}"
        self.stored.setdefault(
            key,
            ConfigRow(
                uuid.uuid4(), name, version, settings, file_path, sha256, False, self.eval_runs.get(key, 0)
            ),
        )

    def activate(self, config_id: uuid.UUID) -> None:
        for key, row in list(self.stored.items()):
            self.stored[key] = ConfigRow(
                row.id,
                row.name,
                row.version,
                row.settings,
                row.file_path,
                row.file_sha256,
                row.id == config_id,
                row.eval_runs,
            )

    def embeddings_complete(self, strategy: str, model: str) -> bool:
        self.embeddings_calls += 1
        return self.complete


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def registry(
    tmp_path: Path, default_id: str = "demo.v1", repo: FakeRepo | None = None, clock: Clock | None = None
) -> tuple[ConfigRegistry, FakeRepo, Clock]:
    repo = repo or FakeRepo()
    clock = clock or Clock()
    return ConfigRegistry(repo, tmp_path, default_id, clock=clock), repo, clock


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# --- files into the database ------------------------------------------------------------------


def test_FR_ADM_03_valid_files_are_copied_into_the_database_once(tmp_path: Path) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml())
    write(tmp_path, "demo.v2.yaml", config_yaml(version=2))
    reg, repo, _ = registry(tmp_path)

    reg.sync()
    reg.sync()  # a second pass changes nothing

    assert sorted(repo.stored) == ["demo.v1", "demo.v2"]
    assert "name" not in repo.stored["demo.v1"].settings  # stored without name and version
    assert repo.stored["demo.v1"].settings["retrieval_mode"] == "hybrid"
    assert reg.invalid_files() == []


def test_FR_ADM_03_ac2_an_invalid_file_is_reported_with_file_and_field_and_not_offered(
    tmp_path: Path,
) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml())
    write(tmp_path, "bad.v1.yaml", config_yaml(name="bad", rerank_top_n=99))
    write(tmp_path, "broken.v1.yaml", "key: [unclosed\n")
    reg, repo, _ = registry(tmp_path)

    reg.sync()

    assert sorted(repo.stored) == ["demo.v1"]
    messages = reg.invalid_files()
    assert any("bad.v1.yaml" in m and "rerank_top_n" in m for m in messages)
    assert any("broken.v1.yaml" in m for m in messages)


def test_FR_ADM_03_a_file_name_that_does_not_match_its_content_is_invalid(tmp_path: Path) -> None:
    write(tmp_path, "demo.v7.yaml", config_yaml(version=1))
    reg, repo, _ = registry(tmp_path)
    reg.sync()
    assert repo.stored == {}
    assert "demo.v1.yaml" in reg.invalid_files()[0]


def test_FR_ADM_03_ac1_a_changed_file_is_never_applied_and_is_reported(tmp_path: Path) -> None:
    path = write(tmp_path, "demo.v1.yaml", config_yaml(rrf_k=60))
    reg, repo, _ = registry(tmp_path)
    reg.sync()
    original = repo.stored["demo.v1"]

    path.write_text(config_yaml(rrf_k=10), encoding="utf-8")  # an edit of a loaded version
    reg.sync()

    assert repo.stored["demo.v1"] == original  # the loaded version stays
    assert any("changed after it was loaded" in m for m in reg.invalid_files())


def test_FR_ADM_03_a_used_version_says_so_when_it_was_edited(tmp_path: Path) -> None:
    path = write(tmp_path, "demo.v1.yaml", config_yaml())
    reg, repo, _ = registry(tmp_path)
    reg.sync()
    row = repo.stored["demo.v1"]
    repo.stored["demo.v1"] = ConfigRow(
        row.id, row.name, row.version, row.settings, row.file_path, row.file_sha256, False, 3
    )
    path.write_text(config_yaml(rrf_k=10), encoding="utf-8")
    reg.sync()
    assert any("used by an eval run" in m for m in reg.invalid_files())


def test_FR_ADM_04_with_no_active_config_the_default_is_activated(tmp_path: Path) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml())
    write(tmp_path, "demo.v2.yaml", config_yaml(version=2))
    reg, repo, _ = registry(tmp_path, default_id="demo.v2")
    reg.sync()
    assert [k for k, r in repo.stored.items() if r.is_active] == ["demo.v2"]


# --- the chat's active config -----------------------------------------------------------------


def test_FR_ADM_04_active_config_is_built_from_the_database_row(tmp_path: Path) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml(k_vector=33))
    reg, _, _ = registry(tmp_path)
    config = reg.active()
    assert config.id == "demo.v1" and config.retrieval.k_vector == 33


def test_FR_ADM_04_active_config_is_cached_for_30_seconds(tmp_path: Path) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml())
    reg, repo, clock = registry(tmp_path)
    first = reg.active()
    repo.fail = True  # the database going away does not matter inside the cache window
    clock.now = ACTIVE_TTL_S - 1
    assert reg.active() is first


def test_FR_ADM_04_without_a_database_the_default_file_is_used(tmp_path: Path) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml(k_vector=21))
    repo = FakeRepo()
    repo.fail = True
    reg, _, _ = registry(tmp_path, repo=repo)
    assert reg.active().retrieval.k_vector == 21  # first call: nothing synced, read from the file


def test_FR_ADM_04_activation_takes_effect_for_the_next_question_without_a_restart(tmp_path: Path) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml(k_vector=11))
    write(tmp_path, "demo.v2.yaml", config_yaml(version=2, k_vector=22))
    reg, repo, _ = registry(tmp_path)
    assert reg.active().retrieval.k_vector == 11
    second = repo.stored["demo.v2"].id

    reg.activate(second)

    assert reg.active().retrieval.k_vector == 22  # cache cleared, no waiting for the TTL
    assert [k for k, r in repo.stored.items() if r.is_active] == ["demo.v2"]  # exactly one active


# --- listing and activation -------------------------------------------------------------------


def test_FR_ADM_03_list_shows_usage_immutability_and_embeddings(tmp_path: Path) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml())
    repo = FakeRepo()
    repo.eval_runs["demo.v1"] = 2
    reg, _, _ = registry(tmp_path, repo=repo)

    [view] = reg.list()

    assert (view.name, view.version, view.is_active) == ("demo", 1, True)
    assert view.immutable is True and view.eval_runs == 2
    assert view.embeddings_complete is True
    assert view.settings["retrieval_mode"] == "hybrid"


def test_FR_ADM_03_a_new_file_appears_in_the_list_without_a_restart(tmp_path: Path) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml())
    reg, _, _ = registry(tmp_path)
    assert len(reg.list()) == 1
    write(tmp_path, "demo.v2.yaml", config_yaml(version=2))
    assert len(reg.list()) == 2


def test_FR_ADM_03_embedding_completeness_is_cached_for_a_minute(tmp_path: Path) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml())
    reg, repo, clock = registry(tmp_path)
    reg.list()
    reg.list()
    assert repo.embeddings_calls == 1
    clock.now = 61
    reg.list()
    assert repo.embeddings_calls == 2


def test_FR_ADM_04_activation_is_blocked_while_embeddings_are_incomplete(tmp_path: Path) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml())
    write(tmp_path, "demo.v2.yaml", config_yaml(version=2))
    reg, repo, _ = registry(tmp_path)
    reg.sync()
    repo.complete = False
    with pytest.raises(EmbeddingsIncompleteError):
        reg.activate(repo.stored["demo.v2"].id)
    assert repo.stored["demo.v2"].is_active is False  # nothing changed


def test_FR_ADM_04_unknown_config_id_is_not_found(tmp_path: Path) -> None:
    write(tmp_path, "demo.v1.yaml", config_yaml())
    reg, _, _ = registry(tmp_path)
    with pytest.raises(ConfigNotFoundError):
        reg.activate(uuid.uuid4())


def test_FR_ADM_03_the_shipped_configs_pass_the_registry(tmp_path: Path) -> None:
    reg = ConfigRegistry(FakeRepo(), MODEL_CONFIGS, "hybrid-rerank.v1")
    assert reg.active().id == "hybrid-rerank.v1"
    assert reg.invalid_files() == []
    assert {v.name for v in reg.list()} == {"hybrid-rerank", "hybrid"}


# --- HTTP -------------------------------------------------------------------------------------

PASSWORD = "pw-for-tests"
SECRET = "unit-test-secret-" + "z" * 20


@pytest.fixture
def make_client(tmp_path: Path) -> Callable[..., tuple[httpx.AsyncClient, FakeRepo, str]]:
    def factory(**repo_attrs: Any) -> tuple[httpx.AsyncClient, FakeRepo, str]:
        write(tmp_path, "demo.v1.yaml", config_yaml())
        write(tmp_path, "demo.v2.yaml", config_yaml(version=2))
        reg, repo, _ = registry(tmp_path)
        for key, value in repo_attrs.items():
            setattr(repo, key, value)

        class NoAttempts:
            def failures_since(self, ip_hash: str, since: Any) -> list[Any]:
                return []

            def record(self, ip_hash: str, success: bool) -> None:
                return None

        auth = AdminAuth(
            NoAttempts(),
            "admin",
            PasswordHasher(time_cost=1, memory_cost=8, parallelism=1).hash(PASSWORD),
            SECRET,
        )
        token = auth.login("admin", PASSWORD, "1.2.3.4")
        app = create_app(
            Settings(_env_file=None),  # type: ignore[call-arg]
            readiness_checks={},
            services={"configs": reg, "admin_auth": auth},
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
        )
        return client, repo, token

    return factory


def admin(token: str) -> dict[str, str]:
    return {"cookie": f"{COOKIE_NAME}={token}"}


async def test_FR_ADM_03_admin_lists_the_configs(make_client: Callable[..., Any]) -> None:
    client, _, token = make_client()
    async with client:
        response = await client.get("/v1/admin/configs", headers=admin(token))
    assert response.status_code == 200
    body = response.json()
    assert [(c["name"], c["version"]) for c in body] == [("demo", 1), ("demo", 2)]
    assert body[0]["is_active"] is True and body[1]["is_active"] is False
    assert {"id", "file_path", "immutable", "embeddings_complete", "eval_runs", "settings"} <= set(body[0])


async def test_FR_ADM_01_config_endpoints_need_an_admin_cookie(make_client: Callable[..., Any]) -> None:
    client, repo, _ = make_client()
    async with client:
        listing = await client.get("/v1/admin/configs")
        activate = await client.post(f"/v1/admin/configs/{uuid.uuid4()}/activate")
    assert (listing.status_code, activate.status_code) == (401, 401)
    assert repo.stored == {}  # nothing was even synced


async def test_FR_ADM_04_activating_returns_the_config_and_switches_it(
    make_client: Callable[..., Any],
) -> None:
    client, repo, token = make_client()
    async with client:
        await client.get("/v1/admin/configs", headers=admin(token))
        target = repo.stored["demo.v2"].id
        response = await client.post(f"/v1/admin/configs/{target}/activate", headers=admin(token))
    assert response.status_code == 200
    assert response.json()["version"] == 2 and response.json()["is_active"] is True


async def test_FR_ADM_04_incomplete_embeddings_are_409_with_the_contract_code(
    make_client: Callable[..., Any],
) -> None:
    client, repo, token = make_client(complete=False)
    async with client:
        await client.get("/v1/admin/configs", headers=admin(token))
        response = await client.post(
            f"/v1/admin/configs/{repo.stored['demo.v2'].id}/activate", headers=admin(token)
        )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "embeddings_incomplete"


async def test_FR_ADM_04_unknown_config_is_404_and_a_bad_id_is_400(make_client: Callable[..., Any]) -> None:
    client, _, token = make_client()
    async with client:
        missing = await client.post(f"/v1/admin/configs/{uuid.uuid4()}/activate", headers=admin(token))
        invalid = await client.post("/v1/admin/configs/not-a-uuid/activate", headers=admin(token))
    assert (missing.status_code, invalid.status_code) == (404, 400)
