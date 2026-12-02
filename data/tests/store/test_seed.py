"""Tests for the sample seed (NFR-MAIN-04): the committed sample files and the seed command."""

from __future__ import annotations

from pathlib import Path

import pytest
from aletheia_data.ingestion.embedding import EMBEDDING_DIMENSION
from aletheia_data.ingestion.normalise import Normaliser
from aletheia_data.ingestion.parse_complaints import parse_complaints
from aletheia_data.ingestion.parse_recalls import parse_recalls
from aletheia_data.ingestion.scrub import scrub_text_counting
from aletheia_data.ingestion.seed import (
    COMPLAINTS_FILE,
    RECALLS_FILE,
    SAMPLES_DIR,
    SeedError,
    seed,
)
from sqlalchemy import Connection, text

MAKES = {"FORD", "TESLA", "VOLKSWAGEN"}


class FakeEmbedder:
    model_id = "bge-m3"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.01] * EMBEDDING_DIMENSION for _ in texts]


def test_NFR_MAIN_04_sample_files_hold_about_500_recalls_and_2000_complaints_of_three_makes() -> None:
    recalls = list(parse_recalls(SAMPLES_DIR / RECALLS_FILE))
    complaints = list(parse_complaints(SAMPLES_DIR / COMPLAINTS_FILE))
    assert len(recalls) == 500
    assert len(complaints) == 2000
    normaliser = Normaliser.from_reference()
    makes = {normaliser.canonical_make(v.make) for record in (*recalls, *complaints) for v in record.vehicles}
    assert makes == MAKES
    assert all(2019 <= v.model_year <= 2025 for record in complaints for v in record.vehicles)


def test_NFR_MAIN_04_sample_files_are_small_enough_to_commit() -> None:
    total = sum(path.stat().st_size for path in SAMPLES_DIR.glob("*.zip"))
    assert total < 2_000_000


def test_NFR_PRIV_03_sample_complaints_hold_no_email_or_phone_number() -> None:
    complaints = list(parse_complaints(SAMPLES_DIR / COMPLAINTS_FILE))
    assert sum(scrub_text_counting(c.narrative)[1] for c in complaints) == 0


def test_NFR_MAIN_04_missing_sample_file_is_reported_clearly(conn: Connection, tmp_path: Path) -> None:
    with pytest.raises(SeedError, match="sample file not found"):
        seed(conn, samples_dir=tmp_path, embed=False)


@pytest.mark.integration
def test_NFR_MAIN_04_seed_loads_records_chunks_and_vectors_and_is_idempotent(conn: Connection) -> None:
    if conn.execute(text("SELECT count(*) FROM ingestion_runs WHERE status = 'running'")).scalar_one():
        pytest.skip("a real ingestion run is active")
    if conn.execute(text("SELECT count(*) FROM records")).scalar_one():
        pytest.skip("the database already holds records; this test counts exactly")

    first = seed(conn, embedder=FakeEmbedder())
    assert first.upsert.inserted == 2500
    assert first.embedding is not None
    assert (first.embedding.failed, first.embedding.embedded) == (0, first.upsert.chunks_written)
    records = {
        str(row[0]): int(row[1])
        for row in conn.execute(text("SELECT type::text, count(*) FROM records GROUP BY 1"))
    }
    assert records == {"recall": 500, "complaint": 2000}
    makes = set(conn.execute(text("SELECT DISTINCT make FROM record_vehicles")).scalars().all())
    assert makes == MAKES
    chunks = conn.execute(text("SELECT count(*) FROM chunks")).scalar_one()
    assert conn.execute(text("SELECT count(*) FROM embeddings")).scalar_one() == chunks >= 2500
    run = conn.execute(
        text("SELECT status::text, counts, pii_replacements FROM ingestion_runs WHERE id = :id"),
        {"id": first.run_id},
    ).one()
    assert run[0] == "success"
    assert run[1]["records_inserted"] == 2500
    assert run[1]["embeddings_written"] == chunks

    second = seed(conn, embedder=FakeEmbedder())
    assert (second.upsert.inserted, second.upsert.updated, second.upsert.unchanged) == (0, 0, 2500)
    assert second.embedding is not None
    assert second.embedding.embedded == 0
    assert conn.execute(text("SELECT count(*) FROM chunks")).scalar_one() == chunks
    assert conn.execute(text("SELECT count(*) FROM embeddings")).scalar_one() == chunks
