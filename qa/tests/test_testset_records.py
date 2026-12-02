"""FR-EVAL-01 criterion: every expected record ID exists in the loaded data (read-only database check)."""

import os
from pathlib import Path

import pytest
from aletheia_qa.evals.testset import load_testset

FULL_LOAD_MIN_RECORDS = 100_000  # the real load has about 188k records; CI holds the small sample
ROOT = Path(__file__).resolve().parents[2]
DRAFT = ROOT / "qa" / "testsets" / "testset-1.0.0-draft.jsonl"


def _env() -> dict[str, str]:
    values = dict(os.environ)
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, _, value = line.partition("=")
                values.setdefault(key.strip(), value.strip().strip('"'))
    return values


@pytest.mark.integration
def test_FR_EVAL_01_every_expected_record_id_exists_in_the_loaded_data() -> None:
    psycopg = pytest.importorskip("psycopg")
    env = _env()
    if "POSTGRES_PASSWORD" not in env:
        pytest.skip("no database settings")
    wanted = sorted({r for c in load_testset(DRAFT).cases for r in c.expected_record_ids})
    with psycopg.connect(
        host=env.get("POSTGRES_HOST", "localhost"),
        port=int(env.get("POSTGRES_PORT", "5432")),
        dbname=env.get("POSTGRES_DB", "aletheia"),
        user=env.get("POSTGRES_USER", "aletheia"),
        password=env["POSTGRES_PASSWORD"],
        connect_timeout=5,
        options="-c default_transaction_read_only=on",
    ) as connection:
        total = connection.execute("SELECT count(*) FROM records").fetchone()
        if total is None or total[0] < FULL_LOAD_MIN_RECORDS:
            pytest.skip("the database holds only a sample, not the full load")
        rows = connection.execute("SELECT id FROM records WHERE id = ANY(%s)", (wanted,))
        found = {row[0] for row in rows}
    assert sorted(set(wanted) - found) == []
