"""Tests for the embedding stage (FR-ING-07), with a fake embedder: no GPU and no model download."""

from __future__ import annotations

import math
import uuid
from datetime import UTC, date, datetime

import pytest
from aletheia_data.domain import Complaint, make_content_hash
from aletheia_data.domain.ids import complaint_id
from aletheia_data.domain.vehicles import ComponentRef, Vehicle
from aletheia_data.ingestion.embedding import (
    EMBEDDING_DIMENSION,
    EmbeddingStage,
    record_embedding_totals,
    vector_literal,
)
from aletheia_data.ingestion.recordstore import RecordStore
from aletheia_model.errors import LocalModelUnavailableError
from sqlalchemy import Connection, text

pytestmark = pytest.mark.integration

VEHICLE = Vehicle(make="FORD", make_display="Ford", model="F-150", model_display="F-150", model_year=2021)
COMPONENT = ComponentRef(component="Brakes", component_raw="SERVICE BRAKES")


def _complaint(run_id: uuid.UUID, odi: str) -> Complaint:
    body = f"Brakes complaint {odi}\nNarrative: The brakes failed on ride {odi}."
    return Complaint(
        id=complaint_id(odi),
        source_id=odi,
        title=f"Brakes complaint {odi}",
        vehicle_summary="Ford F-150 2021",
        vehicles=[VEHICLE],
        components=[COMPONENT],
        body_text=body,
        content_hash=make_content_hash(body),
        source_file="C.zip",
        retrieved_at=datetime(2026, 12, 2, tzinfo=UTC),
        last_ingestion_run_id=run_id,
        complaint_date=date(2021, 4, 5),
        narrative=body,
    )


class FakeEmbedder:
    """A deterministic fake: the vector of a text depends only on its length. Can be told to fail."""

    def __init__(self, model_id: str = "bge-m3", *, fail_calls: int = 0, fail_on: str | None = None) -> None:
        self.model_id = model_id
        self.fail_calls = fail_calls
        self.fail_on = fail_on
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail_calls > 0:
            self.fail_calls -= 1
            raise RuntimeError("transient")
        if self.fail_on is not None and any(self.fail_on in t for t in texts):
            raise RuntimeError("always fails for this batch")
        return [[(len(t) % 7 + 1) / 10.0] * EMBEDDING_DIMENSION for t in texts]


def _seed(conn: Connection, run_id: uuid.UUID, count: int) -> None:
    RecordStore(conn).upsert([_complaint(run_id, str(12000000 + i)) for i in range(count)])


def _stage(conn: Connection, embedder: FakeEmbedder, **kwargs: object) -> EmbeddingStage:
    return EmbeddingStage(conn, embedder, sleep=lambda _s: None, **kwargs)  # type: ignore[arg-type]


def _count(conn: Connection, model: str = "bge-m3") -> int:
    return int(
        conn.execute(
            text("SELECT count(*) FROM embeddings WHERE embedding_model = :m"), {"m": model}
        ).scalar_one()
    )


def test_FR_ING_07_every_chunk_gets_a_vector_stored_with_the_model_name(
    conn: Connection, run_id: uuid.UUID
) -> None:
    _seed(conn, run_id, 5)
    result = _stage(conn, FakeEmbedder()).run()
    assert (result.embedded, result.failed, result.batches) == (5, 0, 1)
    assert result.tokens > 0
    assert _count(conn) == 5
    dims = conn.execute(text("SELECT DISTINCT vector_dims(vector) FROM embeddings")).scalars().all()
    assert dims == [1024]


def test_FR_ING_07_chunks_are_embedded_in_batches_of_the_configured_size(
    conn: Connection, run_id: uuid.UUID
) -> None:
    _seed(conn, run_id, 7)
    embedder = FakeEmbedder()
    result = _stage(conn, embedder, batch_size=3).run()
    assert [len(call) for call in embedder.calls] == [3, 3, 1]
    assert (result.embedded, result.batches) == (7, 3)


def test_FR_ING_07_default_batch_size_is_100() -> None:
    assert EmbeddingStage.__init__.__kwdefaults__["batch_size"] == 100  # type: ignore[index]


def test_FR_ING_07_a_rerun_embeds_nothing_new(conn: Connection, run_id: uuid.UUID) -> None:
    _seed(conn, run_id, 4)
    _stage(conn, FakeEmbedder()).run()
    embedder = FakeEmbedder()
    again = _stage(conn, embedder).run()
    assert again.embedded == 0
    assert embedder.calls == []
    assert _count(conn) == 4


def test_FR_ING_07_a_failed_batch_is_retried_and_then_succeeds(conn: Connection, run_id: uuid.UUID) -> None:
    _seed(conn, run_id, 3)
    embedder = FakeEmbedder(fail_calls=2)
    result = _stage(conn, embedder).run()
    assert len(embedder.calls) == 3
    assert (result.embedded, result.failed, result.retries) == (3, 0, 2)


def test_FR_ING_07_chunks_that_still_fail_after_three_attempts_are_listed_and_not_stored(
    conn: Connection, run_id: uuid.UUID
) -> None:
    _seed(conn, run_id, 4)
    bad_chunk = conn.execute(
        text("SELECT id FROM chunks WHERE record_id = 'complaint:12000001'")
    ).scalar_one()
    embedder = FakeEmbedder(fail_on="ride 12000001")
    result = _stage(conn, embedder, batch_size=1).run()
    assert result.failed_chunk_ids == [bad_chunk]
    assert result.embedded == 3
    assert _count(conn) == 3
    assert sum(1 for call in embedder.calls if "ride 12000001" in call[0]) == 3  # three attempts
    stored = conn.execute(text("SELECT count(*) FROM embeddings WHERE chunk_id = :c"), {"c": bad_chunk})
    assert stored.scalar_one() == 0
    # The next run picks the failed chunk up again.
    retry = _stage(conn, FakeEmbedder()).run()
    assert retry.embedded == 1
    assert _count(conn) == 4


@pytest.mark.parametrize(
    "bad_vector", [[0.1] * 10, [math.nan] * EMBEDDING_DIMENSION, [math.inf] * EMBEDDING_DIMENSION]
)
def test_FR_ING_07_wrong_size_or_non_finite_vectors_are_never_stored(
    conn: Connection, run_id: uuid.UUID, bad_vector: list[float]
) -> None:
    _seed(conn, run_id, 2)

    class Broken(FakeEmbedder):
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [bad_vector for _ in texts]

    result = _stage(conn, Broken()).run()
    assert (result.embedded, result.failed) == (0, 2)
    assert _count(conn) == 0


def test_FR_ING_07_two_models_keep_separate_vectors(conn: Connection, run_id: uuid.UUID) -> None:
    _seed(conn, run_id, 3)
    _stage(conn, FakeEmbedder("bge-m3")).run()
    other = _stage(conn, FakeEmbedder("other-model")).run()
    assert other.embedded == 3
    assert (_count(conn, "bge-m3"), _count(conn, "other-model")) == (3, 3)


def test_FR_ING_07_stop_request_keeps_what_is_stored_and_resumes_later(
    conn: Connection, run_id: uuid.UUID
) -> None:
    _seed(conn, run_id, 5)
    batches_seen: list[int] = []

    def stop_after_two() -> bool:
        return len(batches_seen) >= 2

    result = _stage(conn, FakeEmbedder(), batch_size=2).run(
        should_stop=stop_after_two, on_batch=lambda r: batches_seen.append(r.batches)
    )
    assert result.stopped_early is True
    assert result.embedded == 4
    resumed = _stage(conn, FakeEmbedder(), batch_size=2).run()
    assert resumed.embedded == 1
    assert _count(conn) == 5


def test_FR_ING_07_limit_caps_the_number_of_chunks(conn: Connection, run_id: uuid.UUID) -> None:
    _seed(conn, run_id, 6)
    stage = _stage(conn, FakeEmbedder(), batch_size=4)
    assert stage.pending() == 6
    result = stage.run(limit=5)
    assert result.embedded == 5
    assert stage.pending() == 1


def test_FR_ING_07_vector_search_uses_only_vectors_of_the_asked_model(
    conn: Connection, run_id: uuid.UUID
) -> None:
    _seed(conn, run_id, 2)
    _stage(conn, FakeEmbedder("bge-m3")).run()
    _stage(conn, FakeEmbedder("other-model")).run()
    query = vector_literal([0.3] * EMBEDDING_DIMENSION)
    rows = (
        conn.execute(
            text(
                "SELECT embedding_model FROM embeddings WHERE embedding_model = 'bge-m3' "
                "ORDER BY vector <=> CAST(:q AS halfvec) LIMIT 10"
            ),
            {"q": query},
        )
        .scalars()
        .all()
    )
    assert rows == ["bge-m3", "bge-m3"]


def test_FR_ING_07_totals_are_written_to_the_run_row(conn: Connection, run_id: uuid.UUID) -> None:
    _seed(conn, run_id, 3)
    result = _stage(conn, FakeEmbedder()).run()
    record_embedding_totals(conn, run_id, "bge-m3", result)
    row = conn.execute(
        text("SELECT counts, stage_timings, tokens FROM ingestion_runs WHERE id = :id"), {"id": run_id}
    ).one()
    assert row[0]["embeddings_written"] == 3
    assert row[0]["embeddings_failed"] == 0
    assert row[1]["embedding"]["model"] == "bge-m3"
    assert row[2] == result.tokens > 0


def test_FR_ING_07_a_missing_local_model_stops_the_run_instead_of_failing_chunks(
    conn: Connection, run_id: uuid.UUID
) -> None:
    _seed(conn, run_id, 2)

    class Missing(FakeEmbedder):
        def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(texts)
            raise LocalModelUnavailableError("torch is not installed")

    embedder = Missing()
    with pytest.raises(LocalModelUnavailableError):
        _stage(conn, embedder).run()
    assert len(embedder.calls) == 1


def test_FR_ING_07_invalid_settings_are_rejected(conn: Connection) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        EmbeddingStage(conn, FakeEmbedder(), batch_size=0)
    with pytest.raises(ValueError, match="max_attempts"):
        EmbeddingStage(conn, FakeEmbedder(), max_attempts=0)
