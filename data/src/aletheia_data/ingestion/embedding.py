"""Embed chunks and store the vectors (FR-ING-07, db-schema.md section 3: ``embeddings``).

Which chunks: every chunk of the chosen chunking strategy that has **no vector yet for this embedding
model**. A rerun therefore only embeds what is missing (new or changed records, or chunks that failed
earlier), and chunks that already have a vector are never recomputed.

How:

* Chunks are read in keyset order (by chunk ID) in batches of ``batch_size`` (default 100) and embedded with
  the provider's ``embed``. Each batch is stored in its own transaction, so a crash loses at most one batch.
* A model that cannot be loaded at all (``LocalModelUnavailableError``) stops the run at once.
* A failing batch is retried up to ``max_attempts`` times (default 3) with a growing pause. A batch that
  still fails is **not stored**: its chunk IDs go into ``EmbeddingResult.failed_chunk_ids`` (for the report)
  and the load continues with the next batch. Chunks without a vector are never returned by vector search,
  and a later run picks them up again.
* A vector is only stored when it has the right dimension and only finite numbers; anything else counts as
  a failure of the batch. No empty or placeholder vectors are ever written.
* The vector is stored with the model name (``provider.model_id``, e.g. ``bge-m3``), which is part of the
  primary key and selects the partial HNSW index, so vectors of two models never mix.

Tokens: the sum of ``chunks.token_count`` of the embedded chunks (the chunker's own count). A local model
costs nothing, so the cost is 0 for BGE-M3 (``cost_eur`` stays at its default in ``ingestion_runs``).

``max_length``: build the embedder for ingestion with ``max_length`` of at least 1,024
(:func:`default_embedder`). The chunker counts words and punctuation, and a 500-"token" chunk can be longer
than 512 sub-word tokens, which is the embedder's default limit and would silently cut the end of the chunk.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, Protocol
from uuid import UUID

from aletheia_model.errors import LocalModelUnavailableError
from sqlalchemy import Connection, Engine, text

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE: Final = 100
DEFAULT_MAX_ATTEMPTS: Final = 3
EMBEDDING_DIMENSION: Final = 1024
INGEST_MAX_LENGTH: Final = 1024

_NEXT_BATCH_SQL = text(
    """
    SELECT c.id, c.text, c.token_count
    FROM chunks c
    WHERE c.chunking_strategy = :strategy
      AND c.id > :after
      AND NOT EXISTS (
          SELECT 1 FROM embeddings e WHERE e.chunk_id = c.id AND e.embedding_model = :model
      )
    ORDER BY c.id
    LIMIT :limit
    """
)

_PENDING_SQL = text(
    """
    SELECT count(*) FROM chunks c
    WHERE c.chunking_strategy = :strategy
      AND NOT EXISTS (
          SELECT 1 FROM embeddings e WHERE e.chunk_id = c.id AND e.embedding_model = :model
      )
    """
)

_INSERT_SQL = text(
    """
    INSERT INTO embeddings (chunk_id, embedding_model, vector)
    VALUES (:chunk_id, :model, CAST(:vector AS halfvec))
    ON CONFLICT (chunk_id, embedding_model) DO NOTHING
    """
)

_NIL_UUID: Final = UUID(int=0)


class Embedder(Protocol):
    """What the stage needs from an embedding provider (``aletheia_model.BgeM3Embedder`` fits)."""

    model_id: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(slots=True)
class EmbeddingResult:
    """Outcome of one embedding pass."""

    embedded: int = 0
    tokens: int = 0
    batches: int = 0
    retries: int = 0
    seconds: float = 0.0
    stopped_early: bool = False
    failed_chunk_ids: list[UUID] = field(default_factory=lambda: [])

    @property
    def failed(self) -> int:
        return len(self.failed_chunk_ids)


def default_embedder(device: str | None = None) -> Embedder:
    """The BGE-M3 embedder as ingestion needs it (``device`` None = EMBEDDING_DEVICE or auto, and a long
    enough ``max_length``)."""
    from aletheia_model import BgeM3Embedder

    return BgeM3Embedder(device=device, max_length=INGEST_MAX_LENGTH)


def vector_literal(vector: list[float]) -> str:
    """pgvector text form of a vector: ``[0.1,0.2,...]``."""
    return "[" + ",".join(f"{value:.7g}" for value in vector) + "]"


def _check_vectors(vectors: list[list[float]], expected: int) -> None:
    if len(vectors) != expected:
        raise ValueError(f"embedder returned {len(vectors)} vectors for {expected} texts")
    for vector in vectors:
        if len(vector) != EMBEDDING_DIMENSION:
            raise ValueError(f"embedder returned a vector of {len(vector)} dimensions")
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("embedder returned a vector with a non-finite number")


class EmbeddingStage:
    """Embeds the chunks that have no vector yet for the embedder's model."""

    def __init__(
        self,
        target: Engine | Connection,
        embedder: Embedder,
        *,
        strategy: str = "default-v1",
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        pause_seconds: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._target = target
        self.embedder = embedder
        self.strategy = strategy
        self.batch_size = batch_size
        self.max_attempts = max_attempts
        self.pause_seconds = pause_seconds
        self._sleep = sleep
        self._clock = clock

    @property
    def model(self) -> str:
        return self.embedder.model_id

    def pending(self) -> int:
        """Number of chunks of the strategy without a vector for this model."""
        params = {"strategy": self.strategy, "model": self.model}
        if isinstance(self._target, Engine):
            with self._target.connect() as connection:
                return int(connection.execute(_PENDING_SQL, params).scalar_one())
        return int(self._target.execute(_PENDING_SQL, params).scalar_one())

    def run(
        self,
        *,
        limit: int | None = None,
        should_stop: Callable[[], bool] | None = None,
        on_batch: Callable[[EmbeddingResult], None] | None = None,
    ) -> EmbeddingResult:
        """Embed pending chunks, at most ``limit`` of them.

        ``should_stop`` is checked before every batch (a cancelled run keeps what is stored);
        ``on_batch`` is called after every batch with the running result (progress for the report).
        """
        result = EmbeddingResult()
        started = self._clock()
        after = _NIL_UUID
        remaining = limit
        while remaining is None or remaining > 0:
            if should_stop is not None and should_stop():
                result.stopped_early = True
                break
            size = self.batch_size if remaining is None else min(self.batch_size, remaining)
            rows = self._next_batch(after, size)
            if not rows:
                break
            after = rows[-1][0]
            if remaining is not None:
                remaining -= len(rows)
            self._embed_batch(rows, result)
            result.seconds = self._clock() - started
            if on_batch is not None:
                on_batch(result)
        result.seconds = self._clock() - started
        return result

    # -- internals ------------------------------------------------------------------------------

    def _next_batch(self, after: UUID, size: int) -> list[tuple[UUID, str, int]]:
        params = {"strategy": self.strategy, "model": self.model, "after": after, "limit": size}
        if isinstance(self._target, Engine):
            with self._target.connect() as connection:
                rows = connection.execute(_NEXT_BATCH_SQL, params).all()
        else:
            rows = self._target.execute(_NEXT_BATCH_SQL, params).all()
        return [(row[0], str(row[1]), int(row[2])) for row in rows]

    def _embed_batch(self, rows: list[tuple[UUID, str, int]], result: EmbeddingResult) -> None:
        rows = sorted(rows, key=lambda row: len(row[1]))  # similar lengths per sub-batch: less padding
        texts = [row[1] for row in rows]
        result.batches += 1
        vectors: list[list[float]] | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                candidate = self.embedder.embed(texts)
                _check_vectors(candidate, len(texts))
                vectors = candidate
                break
            except LocalModelUnavailableError:
                raise  # a missing model or library is a set-up problem, not a failed batch
            except Exception as exc:
                logger.warning(
                    "embedding batch failed (attempt %d of %d): %s",
                    attempt,
                    self.max_attempts,
                    type(exc).__name__,
                )
                if attempt < self.max_attempts:
                    result.retries += 1
                    self._sleep(self.pause_seconds * attempt)
        if vectors is None:
            result.failed_chunk_ids.extend(row[0] for row in rows)
            return
        params = [
            {"chunk_id": row[0], "model": self.model, "vector": vector_literal(vector)}
            for row, vector in zip(rows, vectors, strict=True)
        ]
        if isinstance(self._target, Engine):
            with self._target.begin() as connection:
                connection.execute(_INSERT_SQL, params)
        else:
            self._target.execute(_INSERT_SQL, params)
        result.embedded += len(rows)
        result.tokens += sum(row[2] for row in rows)


def record_embedding_totals(
    target: Engine | Connection, run_id: UUID, model: str, result: EmbeddingResult
) -> None:
    """Add the embedding stage to ``ingestion_runs``: counts merged into the jsonb, tokens added.

    ``counts`` holds numbers only, so the model name is stored in ``stage_timings`` next to the seconds.
    """
    counts = {
        "embeddings_written": result.embedded,
        "embeddings_failed": result.failed,
        "embedding_batches": result.batches,
        "embedding_retries": result.retries,
    }
    timings = {"embedding": {"seconds": round(result.seconds, 3), "model": model}}
    statement = text(
        """
        UPDATE ingestion_runs
        SET counts = counts || CAST(:counts AS jsonb),
            stage_timings = stage_timings || CAST(:timings AS jsonb),
            tokens = tokens + :tokens
        WHERE id = :run_id
        """
    )
    params = {
        "counts": json.dumps(counts),
        "timings": json.dumps(timings),
        "tokens": result.tokens,
        "run_id": run_id,
    }
    if isinstance(target, Engine):
        with target.begin() as connection:
            connection.execute(statement, params)
    else:
        target.execute(statement, params)
