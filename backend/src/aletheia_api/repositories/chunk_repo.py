"""Chunk search against PostgreSQL + pgvector (FR-RET-01, FR-RET-02, NFR-SEC-03, NFR-SEC-04).

* **Parameterised SQL only.** Every user-controlled value (filters, query text, vector) is a bound
  parameter. The SQL text is assembled from constant fragments with ``psycopg.sql`` and never
  contains a value.
* **Filters are hard constraints inside both searches** (FR-RET-01): the ``allowed`` CTE of
  ``docs/technical/db-schema.md`` section 4 turns the filters into a record-id set that restricts the
  vector and the full-text query. With no filter set the CTE is left out (it would only add a join
  over every record), which allows exactly the same set.
* **Vector search** runs in one transaction with ``hnsw.iterative_scan = relaxed_order`` (pgvector
  iterative scans, decision S-6), so a selective filter still fills the top-k even when none of
  the unfiltered nearest neighbours pass it. Relaxed order may return rows slightly out of order, so
  the result is materialised and sorted again (pgvector's documented recommendation).
* The API role has SELECT only on these tables (NFR-SEC-03); nothing here writes.
"""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any, NamedTuple

import psycopg
from psycopg import sql

from aletheia_api.retrieval.models import Filters, RetrievalError, ScoredChunk

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 1024
# Source of a chunk that was found by campaign number rather than by search. Larger than any RRF
# score (at most the number of lists divided by k + 1).
EXACT_MATCH_SCORE = 1.0

ConnectionFactory = Callable[[], AbstractContextManager["psycopg.Connection[Any]"]]

# --- SQL fragments (constants; values only ever travel as parameters) --------------------------

_ALLOWED_DEF = sql.SQL(
    """allowed AS (
  SELECT DISTINCT v.record_id FROM record_vehicles v
  WHERE (%(make)s::text IS NULL OR v.make = %(make)s::text)
    AND (%(model)s::text IS NULL OR v.model = %(model)s::text)
    AND v.model_year BETWEEN coalesce(%(year_from)s::int, 1950) AND coalesce(%(year_to)s::int, 2100)
    AND (%(components)s::text[] IS NULL OR EXISTS (SELECT 1 FROM record_components c
         WHERE c.record_id = v.record_id AND c.component = ANY(%(components)s::text[])))
)"""
)
_IN_ALLOWED = sql.SQL("AND ch.record_id IN (SELECT record_id FROM allowed)")
_NO_SQL = sql.SQL("")
# Record ids are "recall:<campaign>" or "complaint:<odi>". No percent sign, so no LIKE escaping.
_ONLY_RECALLS = sql.SQL("AND left(ch.record_id, 7) = 'recall:'")
_VEHICLE_PAIRS = sql.SQL("SELECT DISTINCT make, model FROM record_vehicles")
_VEHICLE_LINES = sql.SQL(
    """SELECT record_id, make_display, model_display, array_agg(DISTINCT model_year ORDER BY model_year)
FROM record_vehicles WHERE record_id = ANY(%(ids)s::text[])
GROUP BY record_id, make_display, model_display ORDER BY record_id, make_display, model_display"""
)
MAX_VEHICLES_PER_RECORD = 40
# Distinct records of one kind for a vehicle selection, on the (make, model, model_year) index.
_COUNT_SELECTION = sql.SQL(
    """SELECT count(DISTINCT record_id), min(make_display), min(model_display) FROM record_vehicles
WHERE (%(make)s::text IS NULL OR make = %(make)s::text)
  AND (%(model)s::text IS NULL OR model = %(model)s::text)
  AND model_year BETWEEN coalesce(%(year_from)s::int, 1950) AND coalesce(%(year_to)s::int, 2100)
  AND (%(kind)s::text IS NULL OR record_id LIKE %(kind)s::text || ':%%')"""
)

# "How many" questions: campaigns or complaints and the vehicles the recall reports name as potentially
# affected. ``date_from``/``date_to`` count by the year a recall was reported or a complaint filed.
_COUNT_FACTS = sql.SQL(
    """WITH matched AS (
  SELECT DISTINCT record_id FROM record_vehicles
  WHERE (%(make)s::text IS NULL OR make = %(make)s::text)
    AND (%(model)s::text IS NULL OR model = %(model)s::text)
    AND model_year BETWEEN coalesce(%(year_from)s::int, 1950) AND coalesce(%(year_to)s::int, 2100)
)
SELECT count(*) FILTER (WHERE r.type = 'recall'),
       count(*) FILTER (WHERE r.type = 'complaint'),
       coalesce(sum(r.potentially_affected) FILTER (WHERE r.type = 'recall'), 0),
       (SELECT min(make_display) FROM record_vehicles WHERE make = %(make)s::text),
       (SELECT min(model_display) FROM record_vehicles
        WHERE make = %(make)s::text AND model = %(model)s::text)
FROM matched m JOIN records r ON r.id = m.record_id
WHERE (%(date_from)s::int IS NULL OR extract(year FROM coalesce(r.report_date, r.complaint_date))
       BETWEEN %(date_from)s::int AND %(date_to)s::int)"""
)

_EXISTS_FILTERED = sql.SQL("WITH {allowed} SELECT EXISTS (SELECT 1 FROM allowed)")
_EXISTS_ALL = sql.SQL("SELECT EXISTS (SELECT 1 FROM records)")
_COUNT_FILTERED = sql.SQL("WITH {allowed} SELECT count(*) FROM allowed")
_COUNT_ALL = sql.SQL("SELECT count(*) FROM records")

_SET_HNSW = sql.SQL(
    """SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true),
       set_config('hnsw.ef_search', %(ef_search)s, true),
       set_config('hnsw.max_scan_tuples', %(max_scan_tuples)s, true)"""
)

# D-33: in the vector query the filter must be a correlated EXISTS. With ``IN (SELECT record_id FROM
# allowed)`` the planner hash-joins and sorts every vector and skips the HNSW index. With EXISTS it probes
# each candidate the index returns, and the iterative scan goes on until k rows pass the filter.
_VECTOR_FILTER = sql.SQL(
    """AND EXISTS (
      SELECT 1 FROM record_vehicles v
      WHERE v.record_id = ch.record_id
        AND (%(make)s::text IS NULL OR v.make = %(make)s::text)
        AND (%(model)s::text IS NULL OR v.model = %(model)s::text)
        AND v.model_year BETWEEN coalesce(%(year_from)s::int, 1950) AND coalesce(%(year_to)s::int, 2100)
        AND (%(components)s::text[] IS NULL OR EXISTS (SELECT 1 FROM record_components c
             WHERE c.record_id = v.record_id AND c.component = ANY(%(components)s::text[]))))"""
)

_VECTOR = sql.SQL(
    """WITH relaxed AS MATERIALIZED (
  SELECT ch.id, ch.record_id, ch.text, ch.start_offset, ch.end_offset,
         e.vector <=> %(qvec)s::halfvec(1024) AS distance
  FROM embeddings e JOIN chunks ch ON ch.id = e.chunk_id
  WHERE e.embedding_model = %(model_id)s AND ch.chunking_strategy = %(strategy)s
    {vector_filter}
    {only_recalls}
  ORDER BY {order_by}
  LIMIT %(k)s
)
SELECT id, record_id, 1 - distance AS score, text, start_offset, end_offset
FROM relaxed ORDER BY distance, id"""
)

# websearch_to_tsquery joins terms with '&'. A whole question rarely has every word in one chunk, so
# fts_match = 'any' turns the ANDs into ORs (ts_rank_cd then ranks chunks with more matching terms
# higher). 'all' keeps the contract query unchanged.
_FULLTEXT = sql.SQL(
    """{with_allowed}
SELECT ch.id, ch.record_id, ts_rank_cd(ch.tsv, q.query) AS score,
       ch.text, ch.start_offset, ch.end_offset
FROM chunks ch,
     (SELECT CASE WHEN %(match_any)s::boolean
                  THEN replace(websearch_to_tsquery('english', %(q)s)::text, ' & ', ' | ')::tsquery
                  ELSE websearch_to_tsquery('english', %(q)s)
             END AS query) q
WHERE ch.tsv @@ q.query AND ch.chunking_strategy = %(strategy)s
  {in_allowed}
  {only_recalls}
ORDER BY score DESC, ch.id
LIMIT %(k)s"""
)

# HNSW is approximate: on a small or oddly shaped graph it can miss rows that pass the filter and
# return fewer than k, even with iterative scans. The exact variant orders by an expression the index
# cannot serve (``+ 0``), so the planner scans only the allowed chunks and sorts them: always complete.
_ORDER_INDEXED = sql.SQL("e.vector <=> %(qvec)s::halfvec(1024)")
_ORDER_EXACT = sql.SQL("(e.vector <=> %(qvec)s::halfvec(1024)) + 0")

_BY_SOURCE_ID = sql.SQL(
    """{with_allowed}
SELECT ch.id, ch.record_id, ch.text, ch.start_offset, ch.end_offset
FROM records r JOIN chunks ch ON ch.record_id = r.id
WHERE r.type = 'recall' AND r.source_id = %(source_id)s AND ch.chunking_strategy = %(strategy)s
  {in_allowed}
ORDER BY ch.chunk_index
LIMIT %(limit)s"""
)


_CHUNKS = sql.SQL(
    "SELECT id, record_id, text, start_offset, end_offset FROM chunks WHERE id = ANY(%(ids)s::uuid[])"
)


def _filter_params(filters: Filters) -> dict[str, Any]:
    return {
        "make": filters.make,
        "model": filters.model,
        "year_from": filters.year_from,
        "year_to": filters.year_to,
        "components": filters.components,
    }


def format_halfvec(vector: Sequence[float]) -> str:
    """pgvector text form ``[0.1,0.2,...]``, sent as a parameter and cast with ``::halfvec(1024)``."""
    if len(vector) != EMBEDDING_DIM:
        raise RetrievalError(f"query embedding has {len(vector)} dimensions, expected {EMBEDDING_DIM}")
    if not all(math.isfinite(x) for x in vector):
        raise RetrievalError("query embedding contains NaN or infinite values")
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


@contextmanager
def translate_db_errors(operation: str) -> Iterator[None]:
    try:
        yield
    except psycopg.Error as exc:
        # Class name only: driver messages can contain host and user names.
        logger.warning("retrieval_db_error", extra={"operation": operation, "reason": type(exc).__name__})
        raise RetrievalError(f"{operation} failed ({type(exc).__name__})") from exc


class CountFacts(NamedTuple):
    """The numbers for a "how many" question."""

    recalls: int
    complaints: int
    affected: int  # potentially affected vehicles named in the matching recall reports
    make_display: str | None
    model_display: str | None


class ChunkRepository:
    """Read-only queries over records, chunks and embeddings.

    ``connect`` returns a context manager that yields a psycopg connection, e.g. ``pool.connection``
    of ``aletheia_api.repositories.db.create_pool``. All methods are synchronous; call them with
    ``asyncio.to_thread``.
    """

    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    # -- allowed record set ---------------------------------------------------------------------

    def allowed_exists(self, filters: Filters) -> bool:
        """True when at least one record passes the filters (UC-02 4a check)."""
        with translate_db_errors("allowed_exists"), self._connect() as conn:
            if filters.is_empty:
                row = conn.execute(_EXISTS_ALL).fetchone()
            else:
                query = _EXISTS_FILTERED.format(allowed=_ALLOWED_DEF)
                row = conn.execute(query, _filter_params(filters)).fetchone()
        return bool(row and row[0])

    def count_allowed_records(self, filters: Filters) -> int:
        """Number of records that pass the filters (the refusal reports it as ``records_searched``)."""
        with translate_db_errors("count_allowed_records"), self._connect() as conn:
            if filters.is_empty:
                row = conn.execute(_COUNT_ALL).fetchone()
            else:
                query = _COUNT_FILTERED.format(allowed=_ALLOWED_DEF)
                row = conn.execute(query, _filter_params(filters)).fetchone()
        return int(row[0]) if row else 0

    def count_selection(
        self,
        make: str | None,
        model: str | None,
        year_from: int | None,
        year_to: int | None,
        kind: str | None,
    ) -> tuple[int, str | None, str | None]:
        """(distinct records, display names of make and model) for a make / model / model-year selection.

        ``kind`` is ``"recall"``, ``"complaint"`` or ``None`` for both. One count on the vehicle index.
        """
        params = {"make": make, "model": model, "year_from": year_from, "year_to": year_to, "kind": kind}
        with translate_db_errors("count_selection"), self._connect() as conn:
            row = conn.execute(_COUNT_SELECTION, params).fetchone()
        if not row:
            return (0, None, None)
        # Display names only for what was asked: without a make, min() would name a random make ("Acura").
        make_display = (row[1] or None) if make else None
        model_display = (row[2] or None) if model else None
        return (int(row[0]), make_display, model_display)

    def count_facts(
        self,
        make: str | None,
        model: str | None,
        year_from: int | None,
        year_to: int | None,
        date_from: int | None,
        date_to: int | None,
    ) -> CountFacts:
        """Recalls, complaints and potentially affected vehicles for a "how many" question (one query)."""
        params = {
            "make": make,
            "model": model,
            "year_from": year_from,
            "year_to": year_to,
            "date_from": date_from,
            "date_to": date_to if date_to is not None else date_from,
        }
        with translate_db_errors("count_facts"), self._connect() as conn:
            row = conn.execute(_COUNT_FACTS, params).fetchone()
        if not row:
            return CountFacts(0, 0, 0, None, None)
        return CountFacts(int(row[0]), int(row[1]), int(row[2]), row[3] or None, row[4] or None)

    def vehicle_pairs(self) -> list[tuple[str, str]]:
        """Every distinct (make, model) in the database (about 1,300), for ``VehicleCatalog``."""
        with translate_db_errors("vehicle_pairs"), self._connect() as conn:
            rows = conn.execute(_VEHICLE_PAIRS).fetchall()
        return [(str(r[0]), str(r[1])) for r in rows]

    def vehicle_lines(self, record_ids: Sequence[str]) -> dict[str, str]:
        """Full vehicle list per record as one line ("Ford Explorer 2020, 2021; Lincoln Aviator 2020").

        A recall chunk lists only its first few vehicles; the reranker needs the whole list to see
        that a recall also covers the vehicle in the question. At most 40 vehicles per record.
        """
        if not record_ids:
            return {}
        with translate_db_errors("vehicle_lines"), self._connect() as conn:
            rows = conn.execute(_VEHICLE_LINES, {"ids": list(dict.fromkeys(record_ids))}).fetchall()
        parts: dict[str, list[str]] = {}
        for record_id, make, model, years in rows:
            items = parts.setdefault(str(record_id), [])
            if len(items) < MAX_VEHICLES_PER_RECORD:
                items.append(f"{make} {model} {', '.join(str(y) for y in years)}")
        return {record_id: "; ".join(items) for record_id, items in parts.items()}

    # -- searches -------------------------------------------------------------------------------

    def vector_search(
        self,
        qvec: Sequence[float],
        filters: Filters,
        k: int,
        strategy: str,
        model: str,
        ef_search: int = 100,
        max_scan_tuples: int = 20000,
        only_recalls: bool = False,
    ) -> list[ScoredChunk]:
        """Top ``k`` chunks by cosine similarity (score = 1 - cosine distance), best first."""
        params: dict[str, Any] = {
            "qvec": format_halfvec(qvec),
            "model_id": model,
            "strategy": strategy,
            "k": k,
        }
        if filters.is_empty:
            vector_filter = _NO_SQL
        else:
            vector_filter = _VECTOR_FILTER
            params.update(_filter_params(filters))
        recalls = _ONLY_RECALLS if only_recalls else _NO_SQL
        indexed = _VECTOR.format(vector_filter=vector_filter, only_recalls=recalls, order_by=_ORDER_INDEXED)
        exact = _VECTOR.format(vector_filter=vector_filter, only_recalls=recalls, order_by=_ORDER_EXACT)
        # set_config(..., true) is SET LOCAL as a function, so the values can be bound parameters.
        settings = {"ef_search": str(int(ef_search)), "max_scan_tuples": str(int(max_scan_tuples))}
        with translate_db_errors("vector_search"), self._connect() as conn, conn.transaction():
            conn.execute(_SET_HNSW, settings)
            rows = conn.execute(indexed, params).fetchall()
            if len(rows) < k:
                # Fewer than k may simply be all there is (a narrow filter); the exact scan is cheap
                # then, and it settles whether the index missed something.
                exact_rows = conn.execute(exact, params).fetchall()
                if len(exact_rows) > len(rows):
                    logger.warning(
                        "hnsw_missed_rows", extra={"index_rows": len(rows), "exact_rows": len(exact_rows)}
                    )
                    rows = exact_rows
        return [
            ScoredChunk(
                chunk_id=row[0],
                record_id=row[1],
                score=float(row[2]),
                source="vector",
                vector_rank=rank,
                vector_score=float(row[2]),
                text=row[3],
                start_offset=row[4],
                end_offset=row[5],
            )
            for rank, row in enumerate(rows, start=1)
        ]

    def fulltext_search(
        self,
        q_en: str,
        filters: Filters,
        k: int,
        strategy: str,
        match_any: bool = True,
        only_recalls: bool = False,
    ) -> list[ScoredChunk]:
        """Top ``k`` chunks by ``ts_rank_cd`` for an English query, best first."""
        params: dict[str, Any] = {"q": q_en, "strategy": strategy, "k": k, "match_any": match_any}
        recalls = _ONLY_RECALLS if only_recalls else _NO_SQL
        if filters.is_empty:
            query = _FULLTEXT.format(with_allowed=_NO_SQL, in_allowed=_NO_SQL, only_recalls=recalls)
        else:
            query = _FULLTEXT.format(
                with_allowed=sql.SQL("WITH {allowed}").format(allowed=_ALLOWED_DEF),
                in_allowed=_IN_ALLOWED,
                only_recalls=recalls,
            )
            params.update(_filter_params(filters))
        with translate_db_errors("fulltext_search"), self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            ScoredChunk(
                chunk_id=row[0],
                record_id=row[1],
                score=float(row[2]),
                source="fts",
                fts_rank=rank,
                fts_score=float(row[2]),
                text=row[3],
                start_offset=row[4],
                end_offset=row[5],
            )
            for rank, row in enumerate(rows, start=1)
        ]

    def find_by_source_id(
        self, source_id: str, filters: Filters, strategy: str, limit: int = 6
    ) -> list[ScoredChunk]:
        """Chunks (in text order) of the recall whose campaign number is ``source_id``.

        Empty when no such recall exists or it does not pass the filters.
        """
        params: dict[str, Any] = {"source_id": source_id, "strategy": strategy, "limit": limit}
        if filters.is_empty:
            query = _BY_SOURCE_ID.format(with_allowed=_NO_SQL, in_allowed=_NO_SQL)
        else:
            query = _BY_SOURCE_ID.format(
                with_allowed=sql.SQL("WITH {allowed}").format(allowed=_ALLOWED_DEF),
                in_allowed=_IN_ALLOWED,
            )
            params.update(_filter_params(filters))
        with translate_db_errors("find_by_source_id"), self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            ScoredChunk(
                chunk_id=row[0],
                record_id=row[1],
                score=EXACT_MATCH_SCORE,
                source="exact",
                text=row[2],
                start_offset=row[3],
                end_offset=row[4],
            )
            for row in rows
        ]

    def get_chunks(self, chunk_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, ScoredChunk]:
        """Chunks by ID (for the sources of a stored answer). Missing IDs are absent."""
        if not chunk_ids:
            return {}
        with translate_db_errors("get_chunks"), self._connect() as conn:
            rows = conn.execute(_CHUNKS, {"ids": list(dict.fromkeys(chunk_ids))}).fetchall()
        return {
            row[0]: ScoredChunk(
                chunk_id=row[0],
                record_id=row[1],
                score=0.0,
                source="fused",
                text=row[2],
                start_offset=row[3],
                end_offset=row[4],
            )
            for row in rows
        }
