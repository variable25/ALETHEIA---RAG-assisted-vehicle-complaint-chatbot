"""Vector search completes with an exact scan when the HNSW search returns too few rows (FR-RET-01)."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from aletheia_api.repositories.chunk_repo import EMBEDDING_DIM, ChunkRepository
from aletheia_api.retrieval.models import Filters
from psycopg import sql

VECTOR = [0.0] * (EMBEDDING_DIM - 1) + [1.0]


def row(n: int) -> tuple[Any, ...]:
    return (uuid.UUID(int=n), f"recall:R{n}", 1.0 - n / 100, f"text {n}", 0, 5)


class Cursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class Connection:
    """Answers the SET (1st call), the indexed search (2nd) and the exact search (3rd) in turn."""

    def __init__(self, indexed: list[tuple[Any, ...]], exact: list[tuple[Any, ...]]) -> None:
        self.answers = [[], indexed, exact]
        self.executed: list[str] = []

    def execute(self, query: Any, params: Any = None) -> Cursor:
        self.executed.append(query.as_string() if isinstance(query, sql.Composable) else str(query))
        return Cursor(self.answers[len(self.executed) - 1] if len(self.executed) <= 3 else [])

    @contextmanager
    def transaction(self) -> Iterator[None]:
        yield


def search(conn: Connection, k: int = 5, filters: Filters | None = None) -> list[uuid.UUID]:
    @contextmanager
    def connect() -> Iterator[Connection]:
        yield conn

    repo = ChunkRepository(connect)
    result = repo.vector_search(VECTOR, filters or Filters(make="FORD"), k, "default-v1", "bge-m3")
    return [c.chunk_id for c in result]


def test_FR_RET_01_index_that_misses_rows_is_completed_by_an_exact_scan() -> None:
    conn = Connection(indexed=[row(1)], exact=[row(1), row(2), row(3)])

    found = search(conn)

    assert [i.int for i in found] == [1, 2, 3]
    assert len(conn.executed) == 3
    assert "+ 0" not in conn.executed[1]  # the first search uses the index ordering
    assert "(e.vector <=> %(qvec)s::halfvec(1024)) + 0" in conn.executed[2]
    assert "MATERIALIZED" in conn.executed[2]
    assert "AND EXISTS (" in conn.executed[2]  # the exact scan keeps the filter


def test_FR_RET_01_full_index_result_needs_no_second_search() -> None:
    conn = Connection(indexed=[row(n) for n in range(1, 6)], exact=[])
    assert len(search(conn, k=5)) == 5
    assert len(conn.executed) == 2


def test_FR_RET_01_few_rows_that_the_exact_scan_confirms_are_kept() -> None:
    conn = Connection(indexed=[row(1), row(2)], exact=[row(1), row(2)])
    assert [i.int for i in search(conn)] == [1, 2]
    assert len(conn.executed) == 3


def test_FR_RET_01_exact_scan_also_works_without_filters() -> None:
    conn = Connection(indexed=[], exact=[row(4)])
    assert [i.int for i in search(conn, filters=Filters())] == [4]
    assert "AND EXISTS (" not in conn.executed[2]
