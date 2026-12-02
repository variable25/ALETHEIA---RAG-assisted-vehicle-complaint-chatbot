"""Search indexes and the ``EXPLAIN`` check (FR-ING-08, db-schema.md sections 3 and 4).

The indexes themselves are created by migration ``0001_initial`` (HNSW per embedding model, GIN on
``chunks.tsv``, B-tree on make, model, year and component); they are maintained by PostgreSQL as rows are
inserted. This module does the two things that belong to a load:

* :func:`analyze` refreshes the planner statistics of the tables a load changed, so the planner picks the
  indexes (a table that was just filled has no statistics, and a bad plan would mean a sequential scan);
* :func:`explain_filtered_vector_query` and :func:`explain_filtered_text_query` run ``EXPLAIN`` for the
  filtered retrieval queries of the schema document and :func:`uses_index` tells whether the plan reads an
  index instead of scanning a table (FR-ING-08 acceptance criterion 1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from sqlalchemy import Connection, text

ANALYZED_TABLES = ("records", "record_vehicles", "record_components", "chunks", "embeddings")

HNSW_EF_SEARCH = 100

_ALLOWED_CTE = """
WITH allowed AS (
  SELECT DISTINCT v.record_id FROM record_vehicles v
  WHERE (CAST(:make AS text) IS NULL OR v.make = :make)
    AND (CAST(:model AS text) IS NULL OR v.model = :model)
    AND v.model_year BETWEEN coalesce(CAST(:year_from AS int), 1950) AND coalesce(CAST(:year_to AS int), 2100)
    AND (CAST(:components AS text[]) IS NULL OR EXISTS (SELECT 1 FROM record_components c
         WHERE c.record_id = v.record_id AND c.component = ANY(CAST(:components AS text[]))))
)
"""

# The filter is a correlated EXISTS, not a DISTINCT set joined in. PostgreSQL then plans a semi-join that
# probes each candidate the HNSW index returns (pgvector's iterative scan keeps asking the index for more
# until 50 rows pass the filter). The "allowed set" form of db-schema.md section 4 makes the planner
# hash-join the filter and sort every vector instead, which does not use the HNSW index at all.
_RECORD_FILTER = """
  AND EXISTS (
    SELECT 1 FROM record_vehicles v
    WHERE v.record_id = ch.record_id
      AND (CAST(:make AS text) IS NULL OR v.make = :make)
      AND (CAST(:model AS text) IS NULL OR v.model = :model)
      AND v.model_year BETWEEN coalesce(CAST(:year_from AS int), 1950)
                           AND coalesce(CAST(:year_to AS int), 2100)
      AND (CAST(:components AS text[]) IS NULL OR EXISTS (SELECT 1 FROM record_components c
           WHERE c.record_id = v.record_id AND c.component = ANY(CAST(:components AS text[]))))
  )
"""

VECTOR_QUERY = (
    """
SELECT ch.id, ch.record_id, 1 - (e.vector <=> CAST(:qvec AS halfvec)) AS score
FROM embeddings e JOIN chunks ch ON ch.id = e.chunk_id
WHERE e.embedding_model = 'bge-m3' AND ch.chunking_strategy = :strategy
"""
    + _RECORD_FILTER
    + """
ORDER BY e.vector <=> CAST(:qvec AS halfvec) LIMIT 50
"""
)

TEXT_QUERY = (
    _ALLOWED_CTE  # noqa: S608 - constant text, every value is a bind parameter
    + """
SELECT ch.id, ch.record_id, ts_rank_cd(ch.tsv, q) AS score
FROM chunks ch, websearch_to_tsquery('english', :q_en) q
WHERE ch.tsv @@ q AND ch.chunking_strategy = :strategy
  AND ch.record_id IN (SELECT record_id FROM allowed)
ORDER BY score DESC LIMIT 50
"""
)

_INDEX_NODE: Final = re.compile(
    r"(?:Index Scan|Index Only Scan)(?: Backward)? using (\S+)|Bitmap Index Scan on (\S+)", re.IGNORECASE
)
_SEQ_NODE = re.compile(r"\bSeq Scan on (\S+)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class PlanCheck:
    """``EXPLAIN`` output with the indexes it reads and the tables it scans sequentially."""

    plan: str
    indexes: tuple[str, ...]
    seq_scans: tuple[str, ...]

    @property
    def uses_index(self) -> bool:
        return bool(self.indexes)


def analyze_plan(plan: str) -> PlanCheck:
    """Which indexes and sequential scans an ``EXPLAIN`` text contains."""
    indexes = tuple(dict.fromkeys(first or second for first, second in _INDEX_NODE.findall(plan)))
    seq = tuple(dict.fromkeys(_SEQ_NODE.findall(plan)))
    return PlanCheck(plan=plan, indexes=indexes, seq_scans=seq)


def analyze(connection: Connection, tables: tuple[str, ...] = ANALYZED_TABLES) -> None:
    """``ANALYZE`` the tables a load changed (planner statistics)."""
    for table in tables:
        if table not in ANALYZED_TABLES:
            raise ValueError(f"unexpected table: {table}")
        connection.exec_driver_sql(f"ANALYZE {table}")


def _explain(connection: Connection, sql: str, params: dict[str, object]) -> PlanCheck:
    connection.exec_driver_sql(f"SET LOCAL hnsw.ef_search = {HNSW_EF_SEARCH}")
    connection.exec_driver_sql("SET LOCAL hnsw.iterative_scan = relaxed_order")
    rows = connection.execute(text("EXPLAIN " + sql), params).scalars().all()
    return analyze_plan("\n".join(str(row) for row in rows))


def explain_filtered_vector_query(
    connection: Connection,
    query_vector: str,
    *,
    make: str | None = None,
    model: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    components: list[str] | None = None,
    strategy: str = "default-v1",
) -> PlanCheck:
    """Plan of the filtered vector half of retrieval (``query_vector`` in pgvector text form)."""
    params: dict[str, object] = {
        "make": make,
        "model": model,
        "year_from": year_from,
        "year_to": year_to,
        "components": components,
        "strategy": strategy,
        "qvec": query_vector,
    }
    return _explain(connection, VECTOR_QUERY, params)


def explain_filtered_text_query(
    connection: Connection,
    english_query: str,
    *,
    make: str | None = None,
    model: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    components: list[str] | None = None,
    strategy: str = "default-v1",
) -> PlanCheck:
    """Plan of the filtered full-text half of retrieval."""
    params: dict[str, object] = {
        "make": make,
        "model": model,
        "year_from": year_from,
        "year_to": year_to,
        "components": components,
        "strategy": strategy,
        "q_en": english_query,
    }
    return _explain(connection, TEXT_QUERY, params)
