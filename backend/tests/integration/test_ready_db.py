"""Integration: /v1/ready against the local Postgres as role ``aletheia_api`` (FR-OBS-04, NFR-AVL-02).

Skips when the database or the role is not reachable (CI has Postgres but not the role yet).
Reads ``POSTGRES_*`` and ``ALETHEIA_API_DB_PASSWORD`` from the environment or a ``.env`` in the
working directory.
"""

from __future__ import annotations

import psycopg
import pytest
from aletheia_api.platform.readiness import CheckStatus, make_database_check, run_checks
from aletheia_api.platform.settings import Settings

pytestmark = pytest.mark.integration


def _unreachable_reason(settings: Settings) -> str | None:
    try:
        with psycopg.connect(settings.database_dsn(connect_timeout=2)) as conn:
            conn.execute("SELECT 1")
    except psycopg.Error as exc:
        return type(exc).__name__
    return None


@pytest.fixture
def local_settings() -> Settings:
    settings = Settings()
    reason = _unreachable_reason(settings)
    if reason:
        pytest.skip(f"local database or role aletheia_api not reachable ({reason})")
    return settings


async def test_FR_OBS_04_database_check_ok_against_real_db(local_settings: Settings) -> None:
    results = await run_checks({"database": make_database_check(local_settings)})
    assert results["database"].status is CheckStatus.OK


async def test_NFR_AVL_02_database_check_fails_with_wrong_password(local_settings: Settings) -> None:
    wrong = local_settings.model_copy(update={"aletheia_api_db_password": "definitely-wrong"})  # type: ignore[arg-type]
    results = await run_checks({"database": make_database_check(wrong)})
    assert results["database"].status is CheckStatus.FAILED
