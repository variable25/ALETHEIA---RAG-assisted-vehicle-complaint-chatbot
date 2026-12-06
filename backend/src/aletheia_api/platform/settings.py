"""Runtime settings, read from environment variables (NFR-SEC-01: no secrets in code).

Variable names follow ``docs/technical/env.example``. Everything has a harmless default so
the app and the unit tests start without a real ``.env``; real values come from the
environment (or a git-ignored ``.env`` in the working directory during development).
"""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from typing import Any, Literal

from psycopg.conninfo import make_conninfo
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# The API always connects as this least-privilege role, never as the owner (NFR-SEC-03).
API_DB_ROLE = "aletheia_api"


class Settings(BaseSettings):
    """Process-wide configuration. Field names map to upper-case env vars (``log_level`` -> ``LOG_LEVEL``)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds variables for other services
        case_sensitive=False,
    )

    service_name: str = "aletheia-api"
    log_level: str = "INFO"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "aletheia"
    aletheia_api_db_password: SecretStr = SecretStr("")

    ollama_base_url: str = "http://localhost:11434"
    # Which chat provider answers: "ollama" in development, "mistral" (EU API) when deployed.
    llm_provider: Literal["ollama", "mistral"] = "ollama"
    mistral_api_key: SecretStr = SecretStr("")
    mistral_chat_model: str = "mistral-small-latest"
    # Langfuse Cloud, EU (FR-OBS-01). Without both keys tracing is off.
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_host: str = "https://cloud.langfuse.com"
    active_config: str = "hybrid-rerank.v6"
    # Folders of the versioned config and prompt files (relative to the working directory = repo root).
    config_dir: str = "model/configs"
    prompts_dir: str = "model/prompts"
    # BE-18: where the versioned test sets and the stored runs live, and where the eval job finds this API.
    eval_testset_dir: str = "qa/testsets"
    eval_runs_dir: str = "qa/runs"
    eval_base_url: str = "http://127.0.0.1:8000"
    eval_cost_per_question_eur: float = 0.004
    session_secret: SecretStr = SecretStr("")
    # FR-ADM-01: one admin account from the environment; the password only as an argon2 hash.
    admin_username: str = "admin"
    admin_password_hash: SecretStr = SecretStr("")
    # Local development only: with APP_ENV=development a plain ADMIN_DEV_PASSWORD replaces the hash, so a
    # developer can change it in .env without making a hash. Anywhere else it is ignored (the default is
    # production, and the production compose file sets APP_ENV=production explicitly).
    app_env: Literal["development", "production"] = "production"
    admin_dev_password: SecretStr = SecretStr("")
    # NFR-PRIV-01: the session cookie is Secure. Browsers accept it on http://localhost too.
    session_cookie_secure: bool = True
    # NFR-AVL-04 and NFR-SEC-08. A cap of 0 or less stops all answering.
    rate_limit_session_per_min: int = 20
    rate_limit_ip_per_day: int = 200
    daily_spend_cap_eur: Decimal = Decimal("1.00")
    # Only true behind a proxy you control that sets X-Forwarded-For, otherwise clients could fake it.
    trust_forwarded_for: bool = False
    # NFR-PRIV-02: the daily retention job runs inside the API unless it is run by a scheduler instead.
    retention_enabled: bool = True
    # Load the embedding and rerank models in the background at startup, so the first question is not slow.
    warmup_models: bool = True
    # NFR-SEC-04/08: a request body above this is refused with 413 (a question is at most 1,000 characters).
    max_body_bytes: int = 64 * 1024

    def database_dsn(self, **extra: str | int) -> str:
        """libpq-style conninfo for the ``aletheia_api`` role.

        Contains the password: pass it straight to psycopg and never log it.
        """
        params: dict[str, Any] = {
            "host": self.postgres_host,
            "port": self.postgres_port,
            "dbname": self.postgres_db,
            "user": API_DB_ROLE,
        }
        password = self.aletheia_api_db_password.get_secret_value()
        if password:
            params["password"] = password
        params.update(extra)
        return make_conninfo(**params)


@lru_cache
def get_settings() -> Settings:
    """Cached settings for the running process. Tests build their own ``Settings`` instead."""
    return Settings()
