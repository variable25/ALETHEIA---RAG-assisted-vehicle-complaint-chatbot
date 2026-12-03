"""Value types of the retrieval layer.

``RetrievalSettings`` mirrors the retrieval part of the pipeline config (class diagram 1,
``ConfigSettings``). The defaults exist only so tests and the settings model are complete: the
retriever never hard-codes list sizes, mode, model or strategy, it always receives them.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

ChunkSource = Literal["vector", "fts", "exact", "fused"]
RetrievalMode = Literal["vector", "fts", "hybrid"]
FtsMatch = Literal["any", "all"]
RerankerDevice = Literal["auto", "cpu", "cuda"]


class NoMatchingRecordsError(Exception):
    """The filters match no record at all. Raised before any embedding or search (UC-02 4a).

    The API maps it to the ``no_matching_records`` error event.
    """


class RetrievalError(Exception):
    """A search could not run (database error, timeout, pool exhausted, unusable embedding).

    The message is safe to log (no driver text, no credentials); the cause is chained.
    """


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip().upper()
    return value or None


class Filters(BaseModel):
    """Optional metadata filters (``Filters`` in contracts/openapi.yaml).

    Make and model are stored upper-case in ``record_vehicles``, so they are normalised here.
    Component values are taxonomy values and keep their case.
    """

    model_config = ConfigDict(frozen=True)

    make: str | None = Field(default=None, max_length=100)
    model: str | None = Field(default=None, max_length=100)
    year_from: int | None = Field(default=None, ge=2019, le=2025)
    year_to: int | None = Field(default=None, ge=2019, le=2025)
    components: list[str] | None = Field(default=None, max_length=30)

    @field_validator("make", "model")
    @classmethod
    def _normalise_name(cls, value: str | None) -> str | None:
        return _clean(value)

    @field_validator("components")
    @classmethod
    def _normalise_components(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = [c.strip() for c in value if c.strip()]
        return cleaned or None

    @property
    def is_empty(self) -> bool:
        """True when no filter is set (every record is allowed)."""
        return (
            self.make is None
            and self.model is None
            and self.year_from is None
            and self.year_to is None
            and self.components is None
        )


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """One retrieved chunk.

    ``score`` depends on ``source``: cosine similarity for ``vector``, ``ts_rank_cd`` for ``fts``,
    the RRF sum for ``fused`` and a fixed top score for ``exact``. The ranks and per-list scores
    are kept for debugging and tracing. ``text`` and the offsets travel with the chunk so the
    reranker and the citation step need no second query.
    """

    chunk_id: uuid.UUID
    record_id: str
    score: float
    source: ChunkSource
    vector_rank: int | None = None
    fts_rank: int | None = None
    vector_score: float | None = None
    fts_score: float | None = None
    rerank_score: float | None = None
    text: str = ""
    start_offset: int = 0
    end_offset: int = 0


class RetrievalSettings(BaseModel):
    """Retrieval settings taken from the active pipeline config.

    Field names follow the keys of the YAML files in ``model/configs`` (``retrieval_mode`` is also
    accepted as ``mode``). Keys that belong to other stages (prompts, generation model, ...) are
    ignored here.
    """

    model_config = ConfigDict(frozen=True)

    mode: RetrievalMode = Field(default="hybrid", validation_alias=AliasChoices("retrieval_mode", "mode"))
    k_vector: int = Field(default=50, ge=1, le=500)
    k_fts: int = Field(default=50, ge=1, le=500)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    rerank_candidates: int = Field(default=30, ge=1, le=200)
    chunking_strategy: str = "default-v1"
    embedding_model: str = "bge-m3"
    hnsw_ef_search: int = Field(default=100, ge=1, le=1000)
    hnsw_max_scan_tuples: int = Field(default=20000, ge=1000, le=1_000_000)
    # "any": a chunk matches when it has any query term (ranked by ts_rank_cd). "all" is the
    # strict websearch_to_tsquery behaviour of db-schema section 4, which fails for long questions.
    fts_match: FtsMatch = "any"
    exact_match_boost: bool = True
    max_exact_chunks: int = Field(default=6, ge=1, le=30)
    # Extra searches limited to the make, model and year the question names (retrieval/vehicle.py).
    # They are fused with the normal searches, never replace them. When the question asks about
    # recalls they only look at recalls.
    vehicle_boost: bool = False
    vehicle_boost_k: int = Field(default=20, ge=1, le=100)

    # --- reranking and relevance threshold (FR-RET-03, FR-RET-04) -------------------------------
    reranker_on: bool = True
    reranker_device: RerankerDevice = "auto"  # used when the reranker is built (create_reranker)
    rerank_top_n: int = Field(default=6, ge=3, le=10)
    rerank_timeout_s: float = Field(default=2.0, gt=0, le=10)
    # The reranker also reads the full vehicle list of a recall (the chunk shows only the first few).
    rerank_vehicle_list: bool = False
    # The reranker reads the English translation of a German question (when there is one): the records
    # are English, so "Fahrwerk" finds the Suspension recall that the German words ranked fifth.
    rerank_english: bool = False
    # How many of the ranked chunks the model gets (None: all rerank_top_n). The others still show as
    # "also retrieved". A 7B model refuses more often when six sources compete.
    answer_sources: int | None = Field(default=None, ge=1, le=10)
    # Best reranker score (0..1, sigmoid of the logit) below which the question is refused.
    relevance_threshold: float = Field(default=0.0, ge=0, le=1)
    # Best cosine similarity below which the question is refused when no reranker score exists
    # (reranker off or fallen back to the fused order).
    similarity_threshold: float = Field(default=0.0, ge=0, le=1)

    @model_validator(mode="after")
    def _top_n_fits_candidates(self) -> RetrievalSettings:
        if self.rerank_top_n > self.rerank_candidates:
            raise ValueError("rerank_top_n must not exceed rerank_candidates")
        return self
