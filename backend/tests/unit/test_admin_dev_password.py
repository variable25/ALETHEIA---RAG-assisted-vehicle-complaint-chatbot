"""FR-ADM-01: a plain development password replaces the hash only with APP_ENV=development."""

from __future__ import annotations

from aletheia_api.platform.admin_auth import password_hash_for
from aletheia_api.platform.settings import Settings
from argon2 import PasswordHasher

HASH = PasswordHasher().hash("the-production-password")


def test_FR_ADM_01_development_uses_the_plain_dev_password() -> None:
    used = password_hash_for("development", HASH, "simple-dev")
    assert PasswordHasher().verify(used, "simple-dev")
    assert used != HASH


def test_FR_ADM_01_production_ignores_the_dev_password() -> None:
    assert password_hash_for("production", HASH, "simple-dev") == HASH


def test_FR_ADM_01_development_without_a_dev_password_keeps_the_hash() -> None:
    assert password_hash_for("development", HASH, "") == HASH


def test_FR_ADM_01_the_default_environment_is_production() -> None:
    assert Settings(_env_file=None).app_env == "production"  # type: ignore[call-arg]
