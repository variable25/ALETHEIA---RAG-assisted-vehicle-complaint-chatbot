"""ChunkRepository SQL shape, parameters and error mapping, with a recording fake connection.

NFR-SEC-04: user-controlled values reach the database only as bound parameters.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import psycopg
import pytest
from aletheia_api.repositories.chunk_repo import (
    EMBEDDING_DIM,
    EXACT_MATCH_SCORE,
    ChunkRepository,
    format_halfvec,
)
from aletheia_api.retrieval.models import Filters, RetrievalError
from psycopg import sql

INJECTION = "FORD'; DROP TABLE records; --"
UNIT_VECTOR = [0.0] * (EMBEDDING_DIM - 1) + [1.0]


class FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class RecordingConnection:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows
        self.executed: list[tuple[str, Any]] = []
        self.transactions = 0

    def execute(self, query: Any, params: Any = None) -> FakeCursor:
        text = query.as_string() if isinstance(query, sql.Composable) else str(query)
        self.executed.append((text, params))
        return FakeCursor(self.rows)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self.transactions += 1
        yield


def factory_for(conn: RecordingConnection) -> Callable[[], AbstractContextManager[Any]]:
    @contextmanager
    def connect() -> Iterator[RecordingConnection]:
        yield conn

    return connect


def make_repo(rows: list[tuple[Any, ...]] | None = None) -> tuple[ChunkRepository, RecordingConnection]:
    conn = RecordingConnection(rows or [])
    return ChunkRepository(factory_for(conn)), conn


FULL_FILTERS = Filters(
    make=INJECTION, model="F-150'; --", year_from=2020, year_to=2022, components=["Brakes'; --"]
)


def run_search(repo: ChunkRepository, which: str, filters: Filters) -> None:
    if which == "vector":
        repo.vector_search(UNIT_VECTOR, filters, 50, "default-v1", "bge-m3")
    elif which == "fts":
        repo.fulltext_search(INJECTION, filters, 50, "default-v1")
    elif which == "exact":
        repo.find_by_source_id(INJECTION, filters, "default-v1")
    elif which == "count":
        repo.count_allowed_records(filters)
    else:
        repo.allowed_exists(filters)


@pytest.mark.parametrize("which", ["vector", "fts", "exact", "count", "exists"])
def test_NFR_SEC_04_filters_are_parameters_not_sql_text(which: str) -> None:
    repo, conn = make_repo()

    run_search(repo, which, FULL_FILTERS)

    main_sql, main_params = conn.executed[-1]
    # No user value appears in any executed SQL text...
    for text, _ in conn.executed:
        assert "DROP TABLE" not in text
        assert "F-150" not in text
        assert "Brakes" not in text
        assert "default-v1" not in text
        assert "bge-m3" not in text
    # ...and the filter values are bound parameters.
    assert main_params["make"] == INJECTION.upper()
    assert main_params["model"] == "F-150'; --"
    assert (main_params["year_from"], main_params["year_to"]) == (2020, 2022)
    assert main_params["components"] == ["Brakes'; --"]
    # The query uses named placeholders for all of them.
    for name in ("make", "model", "year_from", "year_to", "components"):
        assert f"%({name})s" in main_sql


def test_NFR_SEC_04_search_text_vector_and_settings_are_parameters() -> None:
    repo, conn = make_repo()
    repo.fulltext_search("brake'; DROP TABLE chunks; --", Filters(), 50, "default-v1")
    text, params = conn.executed[-1]
    assert "DROP TABLE" not in text
    assert params["q"] == "brake'; DROP TABLE chunks; --"

    repo, conn = make_repo()
    repo.vector_search(UNIT_VECTOR, Filters(), 50, "default-v1", "bge-m3", 80, 9000)
    set_text, set_params = conn.executed[0]
    query_text, query_params = conn.executed[1]
    assert "relaxed_order" in set_text  # a constant, not user input
    assert set_params == {"ef_search": "80", "max_scan_tuples": "9000"}
    assert query_params["qvec"].startswith("[0.0,") and query_params["qvec"].endswith(",1.0]")
    assert query_params["model_id"] == "bge-m3" and query_params["strategy"] == "default-v1"
    assert "bge-m3" not in query_text
    assert "1.0]" not in query_text


def test_FR_RET_01_filter_is_inside_both_searches() -> None:
    repo, conn = make_repo()
    repo.vector_search(UNIT_VECTOR, Filters(make="FORD"), 50, "default-v1", "bge-m3")
    repo.fulltext_search("brake", Filters(make="FORD"), 50, "default-v1")

    vector_sql = conn.executed[1][0]
    fts_sql = conn.executed[3][0]  # [2] is the exact-scan fallback of the empty fake result
    # D-33: the vector query uses a correlated EXISTS (so the HNSW index stays in use) and no allowed CTE.
    assert "AND EXISTS (" in vector_sql and "v.record_id = ch.record_id" in vector_sql
    assert "allowed" not in vector_sql
    # The full-text query keeps the allowed set.
    assert "allowed AS (" in fts_sql and "ch.record_id IN (SELECT record_id FROM allowed)" in fts_sql
    # The filter is inside the candidate query (before LIMIT), not applied to its result.
    assert vector_sql.index("AND EXISTS (") < vector_sql.index("LIMIT")
    assert fts_sql.index("IN (SELECT record_id FROM allowed)") < fts_sql.index("LIMIT")


def test_FR_RET_01_without_filters_no_allowed_cte_is_used() -> None:
    repo, conn = make_repo()
    repo.vector_search(UNIT_VECTOR, Filters(), 50, "default-v1", "bge-m3")
    repo.fulltext_search("brake", Filters(), 50, "default-v1")
    repo.find_by_source_id("23V456000", Filters(), "default-v1")
    repo.allowed_exists(Filters())
    repo.count_allowed_records(Filters())

    for text, params in conn.executed[1:]:
        assert "allowed" not in text
        assert params is None or "make" not in params


def test_FR_RET_02_vector_search_uses_one_transaction_with_iterative_scan() -> None:
    repo, conn = make_repo()

    repo.vector_search(UNIT_VECTOR, Filters(make="FORD"), 50, "default-v1", "bge-m3")

    assert conn.transactions == 1
    assert "hnsw.iterative_scan" in conn.executed[0][0] and "relaxed_order" in conn.executed[0][0]
    assert "hnsw.ef_search" in conn.executed[0][0]
    main = conn.executed[1][0]
    assert "<=> %(qvec)s::halfvec(1024)" in main and "MATERIALIZED" in main
    assert "ORDER BY distance" in main  # re-sorted after the relaxed-order scan


def test_FR_RET_02_fulltext_match_mode_is_a_parameter() -> None:
    repo, conn = make_repo()
    repo.fulltext_search("brake failure", Filters(), 50, "default-v1", match_any=False)
    assert conn.executed[0][1]["match_any"] is False
    assert "websearch_to_tsquery('english', %(q)s)" in conn.executed[0][0]


def test_FR_RET_02_rows_become_scored_chunks_with_ranks() -> None:
    a, b = uuid.uuid4(), uuid.uuid4()
    rows = [(a, "recall:A", 0.91, "text a", 0, 6), (b, "complaint:B", 0.5, "text b", 10, 16)]
    repo, _ = make_repo(rows)

    vector = repo.vector_search(UNIT_VECTOR, Filters(), 50, "default-v1", "bge-m3")
    assert [(c.chunk_id, c.record_id, c.vector_rank, c.source) for c in vector] == [
        (a, "recall:A", 1, "vector"),
        (b, "complaint:B", 2, "vector"),
    ]
    assert vector[0].score == pytest.approx(0.91) and vector[0].vector_score == pytest.approx(0.91)
    assert (vector[1].text, vector[1].start_offset, vector[1].end_offset) == ("text b", 10, 16)

    fts = repo.fulltext_search("text", Filters(), 50, "default-v1")
    assert [(c.fts_rank, c.source) for c in fts] == [(1, "fts"), (2, "fts")]


def test_FR_RET_02_exact_rows_become_exact_chunks() -> None:
    a = uuid.uuid4()
    repo, conn = make_repo([(a, "recall:23V456000", "text", 0, 4)])

    result = repo.find_by_source_id("23V456000", Filters(), "default-v1", 3)

    assert [(c.source, c.score, c.record_id) for c in result] == [
        ("exact", EXACT_MATCH_SCORE, "recall:23V456000")
    ]
    assert conn.executed[0][1]["limit"] == 3
    assert "r.type = 'recall'" in conn.executed[0][0]


def test_FR_RET_01_exists_and_count_read_the_first_column() -> None:
    repo, _ = make_repo([(True,)])
    assert repo.allowed_exists(Filters(make="FORD")) is True
    repo, _ = make_repo([])
    assert repo.allowed_exists(Filters(make="FORD")) is False
    repo, _ = make_repo([(42,)])
    assert repo.count_allowed_records(Filters(make="FORD")) == 42
    repo, _ = make_repo([])
    assert repo.count_allowed_records(Filters()) == 0


def test_FR_RET_02_query_vector_must_have_1024_finite_numbers() -> None:
    with pytest.raises(RetrievalError):
        format_halfvec([0.1, 0.2])
    with pytest.raises(RetrievalError):
        format_halfvec([float("nan")] * EMBEDDING_DIM)
    repo, conn = make_repo()
    with pytest.raises(RetrievalError):
        repo.vector_search([0.1], Filters(), 50, "default-v1", "bge-m3")
    assert conn.executed == []  # nothing reached the database


def test_FR_RET_02_database_errors_become_retrieval_errors_without_driver_text() -> None:
    class Failing:
        def __enter__(self) -> Any:
            raise psycopg.OperationalError("connection to server at 10.0.0.5 user aletheia_api failed")

        def __exit__(self, *exc: object) -> None:
            return None

    repo = ChunkRepository(lambda: Failing())

    with pytest.raises(RetrievalError) as info:
        repo.fulltext_search("brake", Filters(), 50, "default-v1")

    assert "10.0.0.5" not in str(info.value)
    assert "aletheia_api" not in str(info.value)
    assert isinstance(info.value.__cause__, psycopg.OperationalError)
