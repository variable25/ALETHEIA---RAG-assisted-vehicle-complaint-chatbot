"""Integration: real SQL of ChunkRepository and HybridRetriever against the local Postgres.

Synthetic data only. Every test runs in ONE transaction on ONE connection opened with the OWNER
credentials (``POSTGRES_USER`` / ``POSTGRES_PASSWORD`` from the environment or ``.env``) and ends
with a ROLLBACK, so nothing is ever committed (the Data team shares this database). The repository
under test uses that same connection. Tests skip when the database is unreachable or the tables do
not exist (CI).

One test connects as the real API role ``aletheia_api`` to check it can read and cannot write
(NFR-SEC-03).
"""

from __future__ import annotations

import contextlib
import datetime
import os
import random
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg
import pytest
from aletheia_api.platform.settings import Settings
from aletheia_api.repositories.chunk_repo import EMBEDDING_DIM, ChunkRepository, format_halfvec
from aletheia_api.repositories.config_repo import ConfigRepository
from aletheia_api.repositories.conversation_repo import ConversationRepository, StoredMessage
from aletheia_api.repositories.db import create_pool
from aletheia_api.repositories.feedback_repo import FeedbackRepository
from aletheia_api.repositories.limits_repo import CostRepository, LoginAttemptRepository, RateLimitRepository
from aletheia_api.repositories.record_repo import RecordRepository
from aletheia_api.repositories.retention_repo import STATEMENTS, RetentionRepository
from aletheia_api.retrieval.hybrid import HybridRetriever
from aletheia_api.retrieval.models import (
    Filters,
    NoMatchingRecordsError,
    RetrievalSettings,
    ScoredChunk,
)
from dotenv import dotenv_values

pytestmark = pytest.mark.integration

STRATEGY = "default-v1"
MODEL = "bge-m3"


# --- helpers -----------------------------------------------------------------------------------


def _owner_dsn() -> str:
    file_values = dotenv_values(Path(".env"))

    def get(name: str, default: str = "") -> str:
        return os.environ.get(name) or file_values.get(name) or default

    return psycopg.conninfo.make_conninfo(
        host=get("POSTGRES_HOST", "localhost"),
        port=int(get("POSTGRES_PORT", "5432")),
        dbname=get("POSTGRES_DB", "aletheia"),
        user=get("POSTGRES_USER", "postgres"),
        password=get("POSTGRES_PASSWORD") or None,
        connect_timeout=3,
    )


@pytest.fixture
def owner_conn() -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    try:
        conn = psycopg.connect(_owner_dsn())
    except psycopg.Error as exc:
        pytest.skip(f"local database not reachable ({type(exc).__name__})")
    try:
        found = conn.execute(
            "SELECT to_regclass('public.records'), to_regclass('public.embeddings')"
        ).fetchone()
        if found is None or found[0] is None or found[1] is None:
            pytest.skip("schema tables not present")
        yield conn
    finally:
        conn.rollback()  # never commit: the database is shared
        conn.close()


def basis(index: int, **extra: float) -> list[float]:
    """Unit vector along axis ``index`` plus small components (``a12=0.3`` adds 0.3 on axis 12)."""
    vector = [0.0] * EMBEDDING_DIM
    vector[index] = 1.0
    for name, value in extra.items():
        vector[int(name[1:])] = value
    return vector


def letters(n: int, width: int = 8) -> str:
    """A letters-only token (the English parser keeps it as one word)."""
    return "".join(chr(97 + (n >> (4 * i)) % 16) for i in range(width)) + "x"


@dataclass
class Corpus:
    conn: psycopg.Connection[tuple[Any, ...]]
    suffix: str
    run_id: uuid.UUID

    def add_record(
        self,
        source_id: str,
        make: str,
        model: str,
        year: int = 2021,
        *,
        kind: str = "recall",
        components: Sequence[str] = ("Brakes",),
        extra_vehicles: Sequence[tuple[str, str, int]] = (),
    ) -> str:
        record_id = f"{kind}:{source_id}"
        self.conn.execute(
            """INSERT INTO records (id, type, source_id, title, vehicle_summary, body_text, content_hash,
                   report_date, manufacturer, defect_summary, narrative, source_file, retrieved_at,
                   last_ingestion_run_id)
               VALUES (%s, %s::record_type, %s, 'synthetic', 'synthetic vehicle', 'synthetic body',
                   repeat('a', 64), current_date, 'synthetic', %s, %s, 'synthetic.txt', now(), %s)""",
            (
                record_id,
                kind,
                source_id,
                "defect" if kind == "recall" else None,
                "narrative" if kind == "complaint" else None,
                self.run_id,
            ),
        )
        for v_make, v_model, v_year in [(make, model, year), *extra_vehicles]:
            self.conn.execute(
                """INSERT INTO record_vehicles
                       (record_id, make, make_display, model, model_display, model_year)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (record_id, v_make, v_make.title(), v_model, v_model.title(), v_year),
            )
        for component in components:
            self.conn.execute(
                "INSERT INTO record_components (record_id, component, component_raw) VALUES (%s, %s, %s)",
                (record_id, component, f"{component} (raw)"),
            )
        return record_id

    def add_chunk(
        self,
        record_id: str,
        text: str,
        vector: Sequence[float] | None = None,
        *,
        index: int = 0,
        strategy: str = STRATEGY,
    ) -> uuid.UUID:
        row = self.conn.execute(
            """INSERT INTO chunks (record_id, chunking_strategy, chunk_index, text, start_offset, end_offset,
                   token_count)
               VALUES (%s, %s, %s, %s, 0, %s, 5) RETURNING id""",
            (record_id, strategy, index, text, len(text)),
        ).fetchone()
        assert row is not None
        chunk_id: uuid.UUID = row[0]
        if vector is not None:
            self.conn.execute(
                "INSERT INTO embeddings (chunk_id, embedding_model, vector)"
                " VALUES (%s, %s, %s::halfvec(1024))",
                (chunk_id, MODEL, format_halfvec(vector)),
            )
        return chunk_id


@pytest.fixture
def corpus(owner_conn: psycopg.Connection[tuple[Any, ...]]) -> Corpus:
    run = owner_conn.execute(
        "INSERT INTO ingestion_runs (scope, status, finished_at)"
        " VALUES ('{}'::jsonb, 'success', now()) RETURNING id"
    ).fetchone()
    assert run is not None
    return Corpus(owner_conn, uuid.uuid4().hex[:8].upper(), run[0])


def locked(conn: psycopg.Connection[tuple[Any, ...]]) -> Callable[[], AbstractContextManager[Any]]:
    """Hand the single test connection to one repository call at a time (calls run in threads)."""
    lock = threading.RLock()

    @contextmanager
    def connect() -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
        with lock:
            yield conn

    return connect


@pytest.fixture
def repo(corpus: Corpus) -> ChunkRepository:
    return ChunkRepository(locked(corpus.conn))


def record_ids(chunks: Sequence[ScoredChunk]) -> set[str]:
    return {c.record_id for c in chunks}


# --- FR-RET-01: filters are hard constraints inside both searches ------------------------------


@pytest.fixture
def mixed_corpus(corpus: Corpus) -> dict[str, Any]:
    """Matching records (make A / model T-150), look-alike decoys, and many closer non-matching chunks."""
    sfx = corpus.suffix
    make, model = f"MATCH{sfx}", "T-150"
    token = letters(int(sfx, 16))
    matching = [
        corpus.add_record(f"TEST-{sfx}-M{i}", make, model, 2020 + i, components=("Brakes",)) for i in range(3)
    ]
    for i, record_id in enumerate(matching):
        corpus.add_chunk(record_id, f"{token} brake line leak number {i}", basis(1, a0=0.3 + 0.01 * i))
    # decoys: same make other model, other make same model: each only half of the filter
    decoy_model = corpus.add_record(f"TEST-{sfx}-D1", make, "OTHER-9", components=("Brakes",))
    decoy_make = corpus.add_record(f"TEST-{sfx}-D2", f"OTHER{sfx}", model, components=("Brakes",))
    corpus.add_chunk(decoy_model, f"{token} decoy model", basis(0, a5=0.01))
    corpus.add_chunk(decoy_make, f"{token} decoy make", basis(0, a6=0.01))
    # 60 non-matching chunks that are all closer to the query (axis 0) than any matching chunk
    far = [
        corpus.add_record(f"TEST-{sfx}-F{i}", f"OTHER{sfx}", "FAR-1", components=("Engine",))
        for i in range(60)
    ]
    for i, record_id in enumerate(far):
        corpus.add_chunk(record_id, f"unrelated engine text {i}", basis(0, **{f"a{20 + i}": 0.01}))
    return {"make": make, "model": model, "matching": set(matching), "token": token}


@pytest.mark.parametrize("force_index", [False, True])
def test_FR_RET_01_filtered_vector_results_all_have_the_filtered_make_and_model(
    corpus: Corpus, repo: ChunkRepository, mixed_corpus: dict[str, Any], force_index: bool
) -> None:
    if force_index:
        corpus.conn.execute("SET LOCAL enable_seqscan = off")
    filters = Filters(make=mixed_corpus["make"], model=mixed_corpus["model"])
    rng = random.Random(7)
    queries = [basis(0), basis(1), basis(0, a1=0.5)] + [
        [rng.uniform(-1, 1) for _ in range(EMBEDDING_DIM)] for _ in range(5)
    ]

    for query in queries:
        results = repo.vector_search(query, filters, 50, STRATEGY, MODEL)
        assert results, "matching chunks exist, so some must come back"
        rows = corpus.conn.execute(
            "SELECT DISTINCT make, model FROM record_vehicles WHERE record_id = ANY(%s)",
            (list(record_ids(results)),),
        ).fetchall()
        # every returned record has a vehicle with the filtered make AND model
        assert record_ids(results) <= mixed_corpus["matching"]
        assert (mixed_corpus["make"], mixed_corpus["model"]) in rows


@pytest.mark.parametrize("force_index", [False, True])
def test_FR_RET_01_filters_still_return_matches_when_top_50_unfiltered_are_all_outside(
    corpus: Corpus, repo: ChunkRepository, mixed_corpus: dict[str, Any], force_index: bool
) -> None:
    if force_index:
        corpus.conn.execute("SET LOCAL enable_seqscan = off")
    query = basis(0)

    unfiltered = repo.vector_search(query, Filters(), 50, STRATEGY, MODEL)
    assert len(unfiltered) == 50
    assert not record_ids(unfiltered) & mixed_corpus["matching"]  # none of the matches is in the top 50

    filtered = repo.vector_search(
        query, Filters(make=mixed_corpus["make"], model="T-150"), 50, STRATEGY, MODEL
    )

    assert record_ids(filtered) == mixed_corpus["matching"]
    assert [c.vector_rank for c in filtered] == [1, 2, 3]
    assert filtered[0].score >= filtered[-1].score  # best first, cosine similarity


def test_FR_RET_01_fulltext_filters_apply_inside_the_query(
    corpus: Corpus, repo: ChunkRepository, mixed_corpus: dict[str, Any]
) -> None:
    token = mixed_corpus["token"]
    both = repo.fulltext_search(token, Filters(), 50, STRATEGY)
    assert len(both) == 5  # 3 matching + 2 decoys carry the token

    only = repo.fulltext_search(token, Filters(make=mixed_corpus["make"], model="T-150"), 50, STRATEGY)
    assert record_ids(only) == mixed_corpus["matching"]
    assert all(c.source == "fts" for c in only)


def test_FR_RET_01_year_and_component_filters(corpus: Corpus, repo: ChunkRepository) -> None:
    sfx = corpus.suffix
    make = f"YEARS{sfx}"
    token = letters(int(sfx, 16) + 1)
    r2020 = corpus.add_record(f"TEST-{sfx}-Y20", make, "M-1", 2020, components=("Brakes",))
    r2022 = corpus.add_record(f"TEST-{sfx}-Y22", make, "M-1", 2022, components=("Engine",))
    # a record with one vehicle outside the year range and one inside: the vehicle rows must match together
    mixed = corpus.add_record(
        f"TEST-{sfx}-Y23", make, "M-1", 2019, components=("Brakes",), extra_vehicles=[(make, "M-2", 2023)]
    )
    for i, record_id in enumerate((r2020, r2022, mixed)):
        corpus.add_chunk(record_id, f"{token} text {i}")

    def search(**kwargs: Any) -> set[str]:
        return record_ids(repo.fulltext_search(token, Filters(make=make, **kwargs), 50, STRATEGY))

    assert search() == {r2020, r2022, mixed}
    assert search(year_from=2021) == {r2022, mixed}
    assert search(year_to=2020) == {r2020, mixed}
    assert search(year_from=2020, year_to=2020) == {r2020}
    assert search(components=["Brakes"]) == {r2020, mixed}
    assert search(components=["Engine", "Brakes"]) == {r2020, r2022, mixed}
    assert search(model="M-2", year_to=2022) == set()  # M-2 exists only in 2023
    assert search(model="M-2", year_from=2023) == {mixed}


def test_FR_RET_01_allowed_exists_and_count_follow_the_filters(corpus: Corpus, repo: ChunkRepository) -> None:
    sfx = corpus.suffix
    make = f"COUNT{sfx}"
    corpus.add_record(f"TEST-{sfx}-C1", make, "M-1", 2021)
    corpus.add_record(f"TEST-{sfx}-C2", make, "M-1", 2024, extra_vehicles=[(make, "M-2", 2024)])

    assert repo.allowed_exists(Filters(make=make))
    assert repo.count_allowed_records(Filters(make=make)) == 2  # DISTINCT records, not vehicle rows
    assert repo.count_allowed_records(Filters(make=make, year_from=2023)) == 1
    assert not repo.allowed_exists(Filters(make=make, model="NOPE"))
    assert repo.count_allowed_records(Filters(make=make, model="NOPE")) == 0
    assert not repo.allowed_exists(Filters(make=f"MISSING{sfx}"))
    assert repo.allowed_exists(Filters())  # no filter: some record exists (ours)
    assert repo.count_allowed_records(Filters()) >= 2


# --- FR-RET-02: full-text, exact campaign number, end to end -----------------------------------


def test_FR_RET_02_fulltext_matches_a_part_name_token_and_ranks_more_terms_higher(
    corpus: Corpus, repo: ChunkRepository
) -> None:
    sfx = corpus.suffix
    token = letters(int(sfx, 16) + 2)
    record = corpus.add_record(f"TEST-{sfx}-T1", f"FTS{sfx}", "M-1")
    two = corpus.add_chunk(record, f"The {token} leaks near the master cylinder", index=0)
    one = corpus.add_chunk(record, f"The {token} only", index=1)
    corpus.add_chunk(record, "nothing relevant here", index=2)

    any_terms = repo.fulltext_search(
        f"Does the {token} cause a master cylinder leak?", Filters(make=f"FTS{sfx}"), 50, STRATEGY
    )
    all_terms = repo.fulltext_search(
        f"Does the {token} cause a master cylinder leak?",
        Filters(make=f"FTS{sfx}"),
        50,
        STRATEGY,
        match_any=False,
    )

    assert [c.chunk_id for c in any_terms] == [two, one]  # more matching terms rank higher
    assert any_terms[0].score > any_terms[1].score
    assert all_terms == []  # AND semantics: no chunk has every word of the question
    assert any_terms[0].text.startswith("The ") and any_terms[0].end_offset == len(any_terms[0].text)


def test_FR_RET_02_fulltext_with_only_stop_words_returns_nothing(
    corpus: Corpus, repo: ChunkRepository
) -> None:
    assert repo.fulltext_search("the of and", Filters(), 50, STRATEGY) == []


def test_FR_RET_02_exact_campaign_lookup(corpus: Corpus, repo: ChunkRepository) -> None:
    sfx = corpus.suffix
    source_id = f"TEST-{sfx}"
    recall = corpus.add_record(source_id, f"EXACT{sfx}", "M-1", 2021)
    complaint = corpus.add_record(source_id, f"EXACT{sfx}", "M-1", 2021, kind="complaint")
    c0 = corpus.add_chunk(recall, "first", index=0)
    c1 = corpus.add_chunk(recall, "second", index=1)
    corpus.add_chunk(recall, "third", index=2)
    corpus.add_chunk(recall, "other strategy", index=0, strategy="alt-v2")
    corpus.add_chunk(complaint, "complaint with the same number", index=0)

    found = repo.find_by_source_id(source_id, Filters(), STRATEGY, limit=2)
    assert [c.chunk_id for c in found] == [c0, c1]  # text order, capped
    assert {c.record_id for c in found} == {recall}  # recalls only, one strategy only
    assert all(c.source == "exact" for c in found)

    assert repo.find_by_source_id(source_id, Filters(make=f"EXACT{sfx}"), STRATEGY)
    assert repo.find_by_source_id(source_id, Filters(make=f"OTHER{sfx}"), STRATEGY) == []  # filters apply
    assert repo.find_by_source_id(f"MISSING-{sfx}", Filters(), STRATEGY) == []


async def test_FR_RET_02_hybrid_end_to_end_campaign_first_and_filters(
    corpus: Corpus, repo: ChunkRepository
) -> None:
    sfx = corpus.suffix
    campaign = f"99V{int(sfx, 16) % 1000:03d}000"  # year 99 does not occur in the real data
    make = f"E2E{sfx}"
    token = letters(int(sfx, 16) + 3)
    target = corpus.add_record(campaign, make, "M-1", 2021)
    target_chunk = corpus.add_chunk(target, "an unrelated first paragraph", basis(7), index=0)
    others = []
    for i in range(5):
        record = corpus.add_record(f"TEST-{sfx}-E{i}", make, "M-1", 2021)
        others.append(corpus.add_chunk(record, f"{token} brake text {i}", basis(0, **{f"a{30 + i}": 0.01})))

    class QueryEmbedder:
        async def aembed(self, texts: list[str]) -> list[list[float]]:
            return [basis(0) for _ in texts]

    retriever = HybridRetriever(repo, QueryEmbedder(), lambda: RetrievalSettings())
    filters = Filters(make=make)

    result = await retriever.retrieve(
        f"{token} problems, and what about recall {campaign.lower()}?", None, filters
    )

    assert result[0].chunk_id == target_chunk and result[0].source == "exact"
    assert {c.chunk_id for c in result[1:]} == set(others)
    assert all(c.source == "fused" and c.vector_rank and c.fts_rank for c in result[1:])
    assert [c.chunk_id for c in result].count(target_chunk) == 1

    # vector-only and fts-only modes both work against the real SQL
    vector_only = await retriever.retrieve("brakes", None, filters, RetrievalSettings(mode="vector"))
    assert {c.chunk_id for c in vector_only} == {target_chunk, *others}
    fts_only = await retriever.retrieve(token, None, filters, RetrievalSettings(mode="fts"))
    assert {c.chunk_id for c in fts_only} == set(others)

    # filters that match nothing: an error before any search
    with pytest.raises(NoMatchingRecordsError):
        await retriever.retrieve("brakes", None, Filters(make=f"NOSUCH{sfx}"))


# --- NFR-SEC-03: the real API role ------------------------------------------------------------


@pytest.fixture
def api_settings() -> Settings:
    settings = Settings()
    try:
        with psycopg.connect(settings.database_dsn(connect_timeout=2)) as conn:
            conn.execute("SELECT 1")
    except psycopg.Error as exc:
        pytest.skip(f"database or role aletheia_api not reachable ({type(exc).__name__})")
    return settings


def test_NFR_SEC_03_api_role_can_search_but_not_modify_source_tables(api_settings: Settings) -> None:
    pool = create_pool(api_settings, max_size=2)
    pool.open(wait=True, timeout=5)
    try:
        repo = ChunkRepository(pool.connection)
        nobody = Filters(make=f"NOSUCH{uuid.uuid4().hex[:8]}")

        # read paths work under the API role, including the HNSW session settings
        assert repo.allowed_exists(nobody) is False
        assert repo.count_allowed_records(nobody) == 0
        assert repo.vector_search(basis(0), nobody, 50, STRATEGY, MODEL) == []
        assert repo.fulltext_search("brake", nobody, 50, STRATEGY) == []
        assert repo.find_by_source_id("00V000000", nobody, STRATEGY) == []
        assert isinstance(repo.vector_search(basis(0), Filters(), 5, STRATEGY, MODEL), list)

        # write paths are refused by the database (nothing could be written anyway: the rows are invalid)
        statements = [
            "INSERT INTO chunks (record_id, chunking_strategy, chunk_index, text, start_offset,"
            " end_offset, token_count) VALUES ('x', 'x', 0, 'x', 0, 1, 1)",
            "UPDATE records SET title = title WHERE false",
            "DELETE FROM chunks WHERE false",
            "DELETE FROM embeddings WHERE false",
        ]
        for statement in statements:
            with pool.connection() as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(statement)  # type: ignore[arg-type]
    finally:
        pool.close()


# --- BE-08: record details for the prompt and the source cards ----------------------------------


def test_FR_GEN_01_record_infos_have_vehicles_years_components_and_date(corpus: Corpus) -> None:
    sfx = corpus.suffix
    rid = corpus.add_record(
        f"INFO-{sfx}",
        f"INFOMAKE{sfx}",
        "ALPHA",
        2021,
        components=("Brakes", "Steering"),
        extra_vehicles=[(f"INFOMAKE{sfx}", "BETA", 2022)],
    )
    complaint = corpus.add_record(f"CMP-{sfx}", f"INFOMAKE{sfx}", "ALPHA", 2020, kind="complaint")

    infos = RecordRepository(locked(corpus.conn)).get_infos([rid, complaint, f"recall:MISSING-{sfx}", rid])

    assert set(infos) == {rid, complaint}  # unknown IDs are absent, duplicates are fine
    info = infos[rid]
    assert (info.type, info.source_id) == ("recall", f"INFO-{sfx}")
    assert info.makes == [f"INFOMAKE{sfx}".title()]
    assert info.models == ["Alpha", "Beta"]
    assert info.years == [2021, 2022]
    assert info.components == ["Brakes", "Steering"]
    assert info.date is not None
    assert infos[complaint].type == "complaint"


def test_FR_GEN_01_record_infos_for_no_ids_do_not_query(corpus: Corpus) -> None:
    assert RecordRepository(locked(corpus.conn)).get_infos([]) == {}


def test_FR_GEN_04_coverage_has_model_year_range_and_last_successful_load(corpus: Corpus) -> None:
    sfx = corpus.suffix
    corpus.add_record(f"COV-{sfx}", f"COVMAKE{sfx}", "ALPHA", 2018)
    corpus.add_record(f"COV2-{sfx}", f"COVMAKE{sfx}", "ALPHA", 2026)

    coverage = RecordRepository(locked(corpus.conn)).get_coverage()

    assert coverage.year_min is not None and coverage.year_min <= 2018
    assert coverage.year_max is not None and coverage.year_max >= 2026
    assert coverage.last_loaded is not None  # the fixture run is a finished, successful run


# --- BE-07: conversations and messages ---------------------------------------------------------


def _msg(
    conversation: uuid.UUID, role: str, text: str, answer_type: str | None = None, **extra: Any
) -> StoredMessage:
    return StoredMessage(
        id=uuid.uuid4(),
        conversation_id=conversation,
        role=role,
        text=text,
        answer_type=answer_type if role == "assistant" else None,
        **extra,
    )


def _stamp(
    repo: ConversationRepository, message: StoredMessage, session: str, title: str | None = None
) -> None:
    """Save a message and give it a real clock time (``now()`` is frozen inside the test transaction)."""
    repo.save_message(message, session, title=title)
    with repo._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        conn.execute("UPDATE messages SET created_at = clock_timestamp() WHERE id = %s", (message.id,))
        conn.execute("SELECT pg_sleep(0.002)")


def _exchange(
    repo: ConversationRepository,
    conversation: uuid.UUID,
    session: str,
    question: str,
    answer: str,
    answer_type: str = "answer",
    first: bool = False,
) -> None:
    _stamp(repo, _msg(conversation, "user", question, language="en"), session, question if first else None)
    _stamp(repo, _msg(conversation, "assistant", answer, answer_type, language="en"), session)


def test_FR_RET_05_turns_are_returned_oldest_first_and_limited_to_the_last_three(corpus: Corpus) -> None:
    repo = ConversationRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"
    for i in range(1, 6):
        _exchange(repo, conversation, session, f"question {i}", f"answer {i}", first=i == 1)

    turns = repo.recent_turns(conversation, session, 3)

    assert [t.question for t in turns] == ["question 3", "question 4", "question 5"]
    assert [t.answer for t in turns] == ["answer 3", "answer 4", "answer 5"]
    assert turns[0].language == "en"


def test_FR_RET_05_small_talk_and_error_turns_are_not_history(corpus: Corpus) -> None:
    repo = ConversationRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"
    _exchange(repo, conversation, session, "Tesla Model 3 seat belt recalls", "Recall X [1].", first=True)
    _exchange(repo, conversation, session, "Hi", "Hello! I am Aletheia", "small_talk")
    _exchange(repo, conversation, session, "broken", "Something went wrong", "error")
    _exchange(repo, conversation, session, "obscure question", "I can't answer that", "refusal")

    turns = repo.recent_turns(conversation, session, 3)

    assert [t.question for t in turns] == ["Tesla Model 3 seat belt recalls", "obscure question"]


def test_NFR_PRIV_01_another_session_sees_nothing_of_a_conversation(corpus: Corpus) -> None:
    repo = ConversationRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"
    _exchange(repo, conversation, session, "my private question", "answer", first=True)

    assert repo.owns(conversation, session) is True
    assert repo.owns(conversation, "someone-else") is False
    assert repo.owns(uuid.uuid4(), session) is False
    assert repo.recent_turns(conversation, "someone-else", 3) == []


def test_FR_UI_07_title_is_the_first_question_cut_to_60_characters(corpus: Corpus) -> None:
    repo = ConversationRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"
    long_question = (
        "Which recalls involved the seat belts of the Tesla Model 3 in 2022 and what was the remedy?"
    )
    repo.save_message(_msg(conversation, "user", long_question), session, title=long_question)
    repo.save_message(_msg(conversation, "user", "second"), session)  # no title: conversation exists already

    row = corpus.conn.execute("SELECT title FROM conversations WHERE id = %s", (conversation,)).fetchone()
    assert row is not None
    assert len(row[0]) <= 60 and row[0].endswith("…")
    assert row[0].startswith("Which recalls involved the seat belts")


def test_FR_RET_05_message_columns_are_stored(corpus: Corpus) -> None:
    repo = ConversationRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"
    chunk_id = str(uuid.uuid4())
    repo.save_message(
        _msg(
            conversation,
            "user",
            "and for 2022?",
            language="en",
            rewritten_question="Tesla Model 3 seat belt recalls for 2022",
            filters={"make": "TESLA"},
        ),
        session,
        title="and for 2022?",
    )
    assistant = _msg(
        conversation,
        "assistant",
        "Answer [1].",
        "answer",
        language="en",
        citations=[{"n": 1, "record_id": "recall:X", "chunk_id": chunk_id, "offsets": [0, 5]}],
        flags=["rerank_fallback"],
        trace_id="trace-9",
    )
    repo.save_message(assistant, session)

    user_row = corpus.conn.execute(
        "SELECT rewritten_question, filters FROM messages WHERE conversation_id = %s AND role = 'user'",
        (conversation,),
    ).fetchone()
    assistant_row = corpus.conn.execute(
        "SELECT answer_type::text, citations, flags, trace_id FROM messages WHERE id = %s", (assistant.id,)
    ).fetchone()
    assert user_row == ("Tesla Model 3 seat belt recalls for 2022", {"make": "TESLA"})
    assert assistant_row is not None
    assert (
        assistant_row[0] == "answer"
        and assistant_row[2] == ["rerank_fallback"]
        and assistant_row[3] == "trace-9"
    )
    assert assistant_row[1][0]["record_id"] == "recall:X"


def test_NFR_SEC_03_api_role_may_write_conversations_and_messages(corpus: Corpus) -> None:
    corpus.conn.execute("SET LOCAL ROLE aletheia_api")  # rolled back with the test transaction
    repo = ConversationRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"

    _exchange(repo, conversation, session, "question", "answer", first=True)

    assert [t.answer for t in repo.recent_turns(conversation, session, 3)] == ["answer"]


# --- BE-12: list, read, rename, delete ---------------------------------------------------------


def test_FR_UI_07_list_is_newest_first_limited_to_30_and_only_this_sessions(corpus: Corpus) -> None:
    repo = ConversationRepository(locked(corpus.conn))
    session, other = f"sess-{corpus.suffix}", f"other-{corpus.suffix}"
    ids: list[uuid.UUID] = []
    for i in range(32):
        conversation = uuid.uuid4()
        ids.append(conversation)
        _stamp(repo, _msg(conversation, "user", f"question {i}"), session, title=f"question {i}")
        corpus.conn.execute(
            "UPDATE conversations SET updated_at = clock_timestamp() WHERE id = %s", (conversation,)
        )
    foreign = uuid.uuid4()
    _stamp(repo, _msg(foreign, "user", "not yours"), other, title="not yours")

    listed = repo.list_conversations(session)

    assert len(listed) == 30
    assert [c.id for c in listed] == list(reversed(ids))[:30]  # newest first
    assert foreign not in {c.id for c in listed}
    assert repo.list_conversations(other)[0].id == foreign
    assert repo.list_conversations("nobody") == []


def test_FR_UI_07_get_returns_messages_in_order_with_the_rating(corpus: Corpus) -> None:
    repo = ConversationRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"
    user = _msg(conversation, "user", "Brake recalls?", language="en", filters={"make": "FORD"})
    answer = _msg(
        conversation,
        "assistant",
        "Recall X [1].",
        "answer",
        citations=[{"n": 1, "record_id": "recall:X", "chunk_id": str(uuid.uuid4()), "offsets": [0, 4]}],
    )
    _stamp(repo, user, session, title="Brake recalls?")
    _stamp(repo, answer, session)
    corpus.conn.execute(
        "INSERT INTO feedback (message_id, rating) VALUES (%s, 'down'::rating_value)", (answer.id,)
    )

    detail = repo.get_conversation(conversation, session)

    assert detail is not None
    assert detail.conversation.title == "Brake recalls?"
    assert [m.role for m in detail.messages] == ["user", "assistant"]
    assert detail.messages[0].filters == {"make": "FORD"} and detail.messages[0].rating is None
    assert detail.messages[1].rating == "down"
    assert detail.messages[1].citations[0]["record_id"] == "recall:X"
    assert repo.get_conversation(conversation, "someone-else") is None
    assert repo.get_conversation(uuid.uuid4(), session) is None


def test_FR_UI_07_rename_and_delete_only_work_for_the_owner_and_delete_is_permanent(corpus: Corpus) -> None:
    repo = ConversationRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"
    _exchange(repo, conversation, session, "question", "answer", first=True)

    assert repo.rename(conversation, "someone-else", "hijacked") is False
    assert repo.rename(conversation, session, "Better title") is True
    row = corpus.conn.execute("SELECT title FROM conversations WHERE id = %s", (conversation,)).fetchone()
    assert row == ("Better title",)

    assert repo.delete(conversation, "someone-else") is False
    assert repo.delete(conversation, session) is True
    assert repo.delete(conversation, session) is False  # already gone
    left = corpus.conn.execute(
        "SELECT count(*) FROM messages WHERE conversation_id = %s", (conversation,)
    ).fetchone()
    assert left == (0,)  # the messages went with it


def test_FR_UI_07_feedback_survives_the_deletion_of_its_conversation(corpus: Corpus) -> None:
    repo = ConversationRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"
    answer = _msg(conversation, "assistant", "answer", "answer")
    _stamp(repo, _msg(conversation, "user", "q"), session, title="q")
    _stamp(repo, answer, session)
    corpus.conn.execute(
        "INSERT INTO feedback (message_id, rating) VALUES (%s, 'up'::rating_value)", (answer.id,)
    )

    repo.delete(conversation, session)

    row = corpus.conn.execute(
        "SELECT rating::text, message_id FROM feedback WHERE rating = 'up' AND message_id IS NULL"
        " AND created_at >= now() - interval '1 minute'"
    ).fetchone()
    assert row is not None  # the rating stays, detached (90-day feedback retention)


def test_FR_UI_07_chunks_of_stored_citations_can_be_read_again(corpus: Corpus) -> None:
    sfx = corpus.suffix
    record = corpus.add_record(f"CH-{sfx}", f"CHMAKE{sfx}", "ALPHA")
    chunk_id = corpus.add_chunk(record, "The passage that was cited.")
    repo = ChunkRepository(locked(corpus.conn))

    found = repo.get_chunks([chunk_id, uuid.uuid4()])

    assert set(found) == {chunk_id}
    assert found[chunk_id].text == "The passage that was cited." and found[chunk_id].record_id == record
    assert repo.get_chunks([]) == {}


def test_NFR_SEC_03_api_role_can_read_list_rename_and_delete(corpus: Corpus) -> None:
    corpus.conn.execute("SET LOCAL ROLE aletheia_api")
    repo = ConversationRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"
    _exchange(repo, conversation, session, "question", "answer", first=True)

    assert [c.id for c in repo.list_conversations(session)] == [conversation]
    detail = repo.get_conversation(conversation, session)
    assert detail is not None and len(detail.messages) == 2
    assert repo.rename(conversation, session, "new") is True
    assert repo.delete(conversation, session) is True


# --- BE-14: counters and costs ------------------------------------------------------------------


def test_NFR_AVL_04_hit_counts_per_key_and_window(corpus: Corpus) -> None:
    repo = RateLimitRepository(locked(corpus.conn))
    key = f"session:test-{corpus.suffix}:min"
    first_window = datetime.datetime(2026, 12, 2, 10, 30, tzinfo=datetime.UTC)
    next_window = first_window + datetime.timedelta(minutes=1)

    assert [repo.hit(key, first_window) for _ in range(3)] == [1, 2, 3]
    assert repo.hit(key, next_window) == 1  # a new window starts again
    assert repo.hit(f"{key}-other", first_window) == 1  # and so does another key


def test_NFR_AVL_04_concurrent_hits_do_not_lose_counts(corpus: Corpus) -> None:
    """Every hit is one atomic upsert; checked with real parallel connections that commit and clean up."""
    dsn = _owner_dsn()
    key = f"session:concurrent-{corpus.suffix}:min"
    window = datetime.datetime(2026, 12, 2, 4, 0, tzinfo=datetime.UTC)
    results: list[int] = []
    lock = threading.Lock()

    def worker() -> None:
        with psycopg.connect(dsn, autocommit=True) as conn:
            repo = RateLimitRepository(lambda: contextlib.nullcontext(conn))
            for _ in range(10):
                count = repo.hit(key, window)
                with lock:
                    results.append(count)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sorted(results) == list(range(1, 51))  # 50 hits, 50 different counts
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute("DELETE FROM rate_limit_buckets WHERE key = %s", (key,))


def test_NFR_SEC_08_costs_add_up_per_day(corpus: Corpus) -> None:
    repo = CostRepository(locked(corpus.conn))
    day = datetime.date(2031, 1, 15)  # a day no real data uses

    assert repo.cost_on(day) == Decimal(0)
    repo.add(day, Decimal("0.0100"), 1)
    repo.add(day, Decimal("0.0250"), 1)
    repo.add(day, Decimal(0), 1)

    assert repo.cost_on(day) == Decimal("0.0350")
    row = corpus.conn.execute("SELECT calls FROM llm_costs_daily WHERE day = %s", (day,)).fetchone()
    assert row == (3,)
    assert repo.cost_on(day + datetime.timedelta(days=1)) == Decimal(0)


def test_NFR_SEC_03_api_role_can_write_counters_and_costs(corpus: Corpus) -> None:
    corpus.conn.execute("SET LOCAL ROLE aletheia_api")
    limits = RateLimitRepository(locked(corpus.conn))
    costs = CostRepository(locked(corpus.conn))
    window = datetime.datetime(2031, 1, 15, tzinfo=datetime.UTC)

    assert limits.hit(f"ip:role-{corpus.suffix}:day", window) == 1
    costs.add(datetime.date(2031, 1, 15), Decimal("0.5"), 1)
    assert costs.cost_on(datetime.date(2031, 1, 15)) == Decimal("0.5")


# --- BE-15: admin login attempts ----------------------------------------------------------------


def test_FR_ADM_01_failed_attempts_are_listed_newest_first_and_only_failures_since_the_cutoff(
    corpus: Corpus,
) -> None:
    repo = LoginAttemptRepository(locked(corpus.conn))
    ip_hash = f"{corpus.suffix}".ljust(64, "a")
    other = f"{corpus.suffix}".ljust(64, "b")
    for success, minutes_ago, ip in [
        (False, 20, ip_hash),
        (False, 5, ip_hash),
        (True, 4, ip_hash),
        (False, 2, ip_hash),
        (False, 1, other),
    ]:
        repo.record(ip, success)
        corpus.conn.execute(
            "UPDATE login_attempts SET attempted_at = now() - make_interval(mins => %s) "
            "WHERE ctid = (SELECT ctid FROM login_attempts WHERE ip_hash = %s"
            " ORDER BY attempted_at DESC LIMIT 1)",
            (minutes_ago, ip),
        )

    since = datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=15)
    failures = repo.failures_since(ip_hash, since)

    assert len(failures) == 2  # the 5- and 2-minute-old failures; not the success, not the 20-minute one
    assert failures[0] > failures[1]  # newest first
    assert len(repo.failures_since(other, since)) == 1


def test_NFR_SEC_03_api_role_can_record_and_read_login_attempts(corpus: Corpus) -> None:
    corpus.conn.execute("SET LOCAL ROLE aletheia_api")
    repo = LoginAttemptRepository(locked(corpus.conn))
    ip_hash = f"{corpus.suffix}".ljust(64, "c")
    repo.record(ip_hash, False)
    assert (
        len(repo.failures_since(ip_hash, datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=1)))
        == 1
    )


# --- records, filters, feedback, retention, configs ----------------------------------------------


def test_FR_UI_05_a_full_record_is_read_with_vehicles_components_and_provenance(corpus: Corpus) -> None:
    sfx = corpus.suffix
    rid = corpus.add_record(f"REC-{sfx}", f"RECMAKE{sfx}", "ALPHA", 2022, components=("Brakes",))
    repo = RecordRepository(locked(corpus.conn))

    record = repo.get_record(rid)

    assert record is not None
    assert (record.type, record.source_id) == ("recall", f"REC-{sfx}")
    assert record.vehicles == [(f"RECMAKE{sfx}".title(), "Alpha", 2022)]
    assert record.components == [("Brakes", "Brakes (raw)")]
    assert record.fields["defect_summary"] == "defect" and record.fields["narrative"] is None
    assert record.source_file == "synthetic.txt" and record.ingestion_run_id == corpus.run_id
    assert repo.get_record(f"recall:MISSING-{sfx}") is None


def test_FR_UI_06_filter_counts_count_records_not_vehicle_rows(corpus: Corpus) -> None:
    sfx = corpus.suffix
    make = f"CNTMAKE{sfx}"
    corpus.add_record(f"C1-{sfx}", make, "ALPHA", 2020, components=("Brakes", "Steering"))
    corpus.add_record(f"C2-{sfx}", make, "ALPHA", 2020, extra_vehicles=[(make, "BETA", 2021)])
    repo = RecordRepository(locked(corpus.conn))

    counts = repo.filter_counts(make.lower())

    assert [(m.value, m.count) for m in counts.makes if m.value == make] == [(make, 2)]
    assert {(m.value, m.count) for m in counts.models} == {("ALPHA", 2), ("BETA", 1)}
    assert {(y.value, y.count) for y in counts.years if y.value in {"2020", "2021"}} == {
        ("2020", 2),
        ("2021", 1),
    }
    assert {(c.value, c.count) for c in counts.components} == {("Brakes", 2), ("Steering", 1)}
    assert repo.filter_counts().models == []  # no make: no models


def test_FR_FB_03_feedback_is_one_row_per_answer_and_the_second_rating_replaces_the_first(
    corpus: Corpus,
) -> None:
    conversations = ConversationRepository(locked(corpus.conn))
    feedback = FeedbackRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"
    _stamp(conversations, _msg(conversation, "user", "Brake recalls?"), session, title="Brake recalls?")
    answer = _msg(conversation, "assistant", "Answer", "answer", trace_id="trace-1")
    _stamp(conversations, answer, session)

    context = feedback.message_context(answer.id, session)
    assert context is not None
    assert (context.conversation_id, context.trace_id, context.question) == (
        conversation,
        "trace-1",
        "Brake recalls?",
    )
    assert feedback.message_context(answer.id, "someone-else") is None  # not this session's answer
    assert feedback.message_context(uuid.uuid4(), session) is None

    first = feedback.upsert(context, "down", ["wrong_facts"], "no")
    second = feedback.upsert(context, "up", [], None)

    assert first == second  # the same row
    rows = feedback.list(rating="up")
    mine = [r for r in rows if r.message_id == answer.id]
    assert len(mine) == 1 and mine[0].reasons == [] and mine[0].comment is None
    assert mine[0].conversation_id == conversation and mine[0].question_text == "Brake recalls?"
    assert [r for r in feedback.list(rating="down") if r.message_id == answer.id] == []


def test_FR_ADM_05_feedback_list_filters(corpus: Corpus) -> None:
    conversations = ConversationRepository(locked(corpus.conn))
    feedback = FeedbackRepository(locked(corpus.conn))
    conversation, session = uuid.uuid4(), f"sess-{corpus.suffix}"
    _stamp(conversations, _msg(conversation, "user", "q"), session, title="q")
    answer = _msg(conversation, "assistant", "a", "answer")
    _stamp(conversations, answer, session)
    context = feedback.message_context(answer.id, session)
    assert context is not None
    feedback.upsert(context, "down", ["wrong_facts", "other"], None)

    assert any(r.message_id == answer.id for r in feedback.list(reason="wrong_facts"))
    assert not any(r.message_id == answer.id for r in feedback.list(reason="wrong_language"))
    assert any(
        r.message_id == answer.id
        for r in feedback.list(since=datetime.date.today() - datetime.timedelta(days=1))
    )
    assert not any(
        r.message_id == answer.id
        for r in feedback.list(since=datetime.date.today() + datetime.timedelta(days=2))
    )
    assert not any(r.message_id == answer.id for r in feedback.list(config_id=uuid.uuid4()))


def test_NFR_PRIV_02_retention_removes_old_rows_and_keeps_young_ones(corpus: Corpus) -> None:
    conn = corpus.conn
    old, young = uuid.uuid4(), uuid.uuid4()
    for conversation, days in ((old, 31), (young, 5)):
        conn.execute(
            "INSERT INTO conversations (id, session_id, title) VALUES (%s, 's', 't')", (conversation,)
        )
        conn.execute(
            "INSERT INTO messages (conversation_id, role, text) VALUES (%s, 'user'::message_role, 'q')",
            (conversation,),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = now() - make_interval(days => %s) WHERE id = %s",
            (days, conversation),
        )
    # feedback: 31 days (text goes), 91 days (row goes), 5 days (stays whole)
    ids: dict[int, uuid.UUID] = {}
    for days in (5, 31, 91):
        row = conn.execute(
            "INSERT INTO feedback (rating, comment, question_text, created_at) VALUES"
            " ('down'::rating_value, 'c', 'q', now() - make_interval(days => %s)) RETURNING id",
            (days,),
        ).fetchone()
        assert row is not None
        ids[days] = row[0]
    conn.execute(
        "INSERT INTO login_attempts (ip_hash, attempted_at, success)"
        " VALUES (%s, now() - interval '2 days', false)",
        ("r" * 64,),
    )
    conn.execute(
        "INSERT INTO rate_limit_buckets (key, window_start, count) VALUES (%s, now() - interval '3 days', 1)",
        (f"retention-{corpus.suffix}",),
    )

    counts = RetentionRepository(locked(conn)).run()

    assert counts["conversations_deleted"] >= 1 and counts["feedback_deleted"] >= 1
    assert counts["feedback_text_removed"] >= 1 and counts["login_attempts_deleted"] >= 1
    assert counts["rate_limit_buckets_deleted"] >= 1
    remaining = {
        r[0]
        for r in conn.execute("SELECT id FROM conversations WHERE id = ANY(%s)", ([old, young],)).fetchall()
    }
    assert remaining == {young}
    kept = conn.execute(
        "SELECT id, comment, question_text FROM feedback WHERE id = ANY(%s)", (list(ids.values()),)
    ).fetchall()
    by_id = {r[0]: r for r in kept}
    assert ids[91] not in by_id  # the 90-day rule
    assert by_id[ids[31]][1:] == (None, None)  # text removed after 30 days, rating kept
    assert by_id[ids[5]][1:] == ("c", "q")


def test_NFR_SEC_03_api_role_can_run_the_retention_rules(corpus: Corpus) -> None:
    corpus.conn.execute("SET LOCAL ROLE aletheia_api")
    counts = RetentionRepository(locked(corpus.conn)).run()
    assert set(counts) == {name for name, _ in STATEMENTS}


def test_FR_ADM_04_config_rows_can_be_inserted_activated_and_checked_for_embeddings(corpus: Corpus) -> None:
    repo = ConfigRepository(locked(corpus.conn))
    name = f"cfg-{corpus.suffix.lower()}"
    repo.insert(name, 1, {"retrieval_mode": "hybrid"}, f"{name}.v1.yaml", "a" * 64)
    repo.insert(name, 1, {"retrieval_mode": "vector"}, f"{name}.v1.yaml", "b" * 64)  # same version: ignored
    repo.insert(name, 2, {"retrieval_mode": "fts"}, f"{name}.v2.yaml", "c" * 64)

    rows = {r.key: r for r in repo.rows() if r.name == name}
    assert set(rows) == {f"{name}.v1", f"{name}.v2"}
    assert rows[f"{name}.v1"].settings == {"retrieval_mode": "hybrid"} and rows[f"{name}.v1"].eval_runs == 0

    repo.activate(rows[f"{name}.v2"].id)
    active = [r.key for r in repo.rows() if r.is_active]
    assert active == [f"{name}.v2"]  # exactly one active, whatever was active before
    repo.activate(rows[f"{name}.v1"].id)
    assert [r.key for r in repo.rows() if r.is_active] == [f"{name}.v1"]


def test_FR_ADM_04_embeddings_are_complete_only_when_every_chunk_has_a_vector(corpus: Corpus) -> None:
    sfx = corpus.suffix
    strategy = f"strat-{sfx.lower()}"
    record = corpus.add_record(f"EMB-{sfx}", f"EMBMAKE{sfx}", "ALPHA")
    repo = ConfigRepository(locked(corpus.conn))

    assert repo.embeddings_complete(strategy, MODEL) is False  # no chunk at all: nothing to search
    with_vector = corpus.add_chunk(record, "has a vector", basis(2), index=0, strategy=strategy)
    assert repo.embeddings_complete(strategy, MODEL) is True
    corpus.add_chunk(record, "has none", None, index=1, strategy=strategy)
    assert repo.embeddings_complete(strategy, MODEL) is False
    assert repo.embeddings_complete(strategy, "another-model") is False
    assert with_vector


def test_NFR_SEC_03_api_role_can_activate_configs_but_nothing_else_on_them(corpus: Corpus) -> None:
    owner = ConfigRepository(locked(corpus.conn))
    name = f"role-{corpus.suffix.lower()}"
    owner.insert(name, 1, {}, f"{name}.v1.yaml", "d" * 64)
    corpus.conn.execute("SET LOCAL ROLE aletheia_api")
    repo = ConfigRepository(locked(corpus.conn))
    target = next(r for r in repo.rows() if r.name == name)
    repo.activate(target.id)
    assert [r.key for r in repo.rows() if r.is_active] == [target.key]
    with pytest.raises(psycopg.errors.InsufficientPrivilege), corpus.conn.transaction():
        corpus.conn.execute("UPDATE pipeline_configs SET settings = '{}'::jsonb WHERE id = %s", (target.id,))


# --- FR-ADM-02: ingestion runs (BE-17) ---------------------------------------------------------


def test_FR_ADM_02_ingestion_repository_lists_reads_and_cancels_a_run(corpus: Corpus) -> None:
    from aletheia_api.repositories.ingestion_repo import IngestionRepository

    repo = IngestionRepository(locked(corpus.conn))
    if repo.running_id() is not None:
        pytest.skip("a real ingestion run is active in this database")
    old = corpus.conn.execute(
        """INSERT INTO ingestion_runs (scope, status, started_at, finished_at, counts)
           VALUES ('{"makes": "all_light", "year_from": 2019, "year_to": 2025}', 'success',
                   now() - interval '2 days', now() - interval '1 day',
                   '{"records_inserted": 3, "records_rejected": 1}') RETURNING id"""
    ).fetchone()
    live = corpus.conn.execute(
        """INSERT INTO ingestion_runs (scope, status, stage_timings)
           VALUES ('{"makes": ["FORD"], "year_from": 2020, "year_to": 2021}', 'running',
                   '{"download": {"state": "running", "progress": 0.5}}') RETURNING id"""
    ).fetchone()
    assert old is not None and live is not None

    assert repo.running_id() == live[0]
    mine = next(r for r in repo.list(500) if r.id == live[0])
    assert mine.status == "running"
    assert mine.current_stage == "download" and mine.scope["makes"] == ["FORD"]
    finished = repo.get(old[0])
    assert finished is not None and finished.counts.read == 4 and finished.counts.rejected == 1
    assert repo.get(uuid.uuid4()) is None

    assert repo.request_cancel(uuid.uuid4()) == "missing"
    assert repo.request_cancel(old[0]) == "not_running"
    assert repo.request_cancel(live[0]) == "requested"
    assert repo.request_cancel(live[0]) == "not_running"  # already asked
    cancelled = repo.get(live[0])
    assert cancelled is not None and cancelled.cancel_requested and cancelled.status == "running"


# --- FR-EVAL-06: eval runs (BE-18) --------------------------------------------------------------


def test_FR_EVAL_06_eval_repository_stores_a_run_once_with_its_results(corpus: Corpus) -> None:
    from aletheia_api.repositories.eval_repo import EvalRepository, NewResult

    repo = EvalRepository(locked(corpus.conn))
    config = corpus.conn.execute(
        """INSERT INTO pipeline_configs (name, version, settings, file_path, file_sha256)
           VALUES (%s, 1, '{}', 'x.yaml', %s) RETURNING id""",
        (f"evaltest{corpus.suffix}", "0" * 64),
    ).fetchone()
    assert config is not None
    if repo.running_id() is not None:
        pytest.skip("a real eval run is active in this database")

    run_id = repo.insert_run(config[0], "1.0.0", {"answer": "v1"}, {"chat": "m"}, "abc1234", 0.02)
    assert repo.running_id() == run_id
    assert repo.find_duplicate(config[0], "1.0.0") == run_id
    running = repo.get_run(run_id)
    assert running is not None and running.status == "running" and running.done == 0
    assert running.config_name == f"evaltest{corpus.suffix}.v1" and running.prompt_versions == {
        "answer": "v1"
    }

    def result(qid: str, answer_type: str | None, error: str | None) -> NewResult:
        scores = {"outcome": "correct", "question": "q?"}
        return NewResult(qid, ["recall:R1"], "text", answer_type, ["recall:R1"], scores, 1500, 10, 5, error)

    results = [result("Q1", "answer", None), result("Q2", "refusal", None), result("Q3", None, "boom")]
    repo.finish_run(run_id, "success", 12.5, 0.003, {"mrr": 0.75}, None, results)
    done = repo.get_run(run_id)
    assert done is not None and done.status == "success" and done.metrics == {"mrr": 0.75}
    assert done.done == 3 and done.errors == 1 and done.duration_s == 12.5 and done.cost_eur == 0.003
    stored = repo.results(run_id)
    assert [r.question_id for r in stored] == ["Q1", "Q2", "Q3"]
    assert stored[1].answer_type == "refusal" and stored[0].scores["outcome"] == "correct"
    assert stored[0].citations == ["recall:R1"] and stored[2].error == "boom"
    assert repo.running_id() is None

    # stored runs are read-only (FR-EVAL-06): a second finish changes nothing
    repo.finish_run(run_id, "failed", 1.0, 9.0, None, "late", [result("Q9", "answer", None)])
    again = repo.get_run(run_id)
    assert again is not None and again.status == "success" and again.done == 3
    assert any(r.id == run_id for r in repo.list_runs())
    assert repo.get_run(uuid.uuid4()) is None
    repo.fail_stale()  # the SQL runs; a fresh run is not stale
    assert repo.average_cost_per_question() is not None


# --- vehicle boost (BE tuning after the first eval, FR-RET-02) -------------------------------


def test_FR_RET_02_only_recalls_limits_both_searches_to_recall_records(
    corpus: Corpus, repo: ChunkRepository
) -> None:
    sfx = corpus.suffix
    make, model = f"BOOST{sfx}", "Z9"
    token = letters(int(sfx, 16) + 5)
    recall = corpus.add_record(f"TEST-{sfx}-R", make, model, 2022, kind="recall")
    complaint = corpus.add_record(f"{sfx}1", make, model, 2022, kind="complaint")
    corpus.add_chunk(recall, f"{token} recall text", basis(2, a0=0.2))
    corpus.add_chunk(complaint, f"{token} complaint text", basis(2, a0=0.1))
    filters = Filters(make=make, model=model, year_from=2022, year_to=2022)

    assert record_ids(repo.fulltext_search(token, filters, 10, STRATEGY)) == {recall, complaint}
    assert record_ids(repo.fulltext_search(token, filters, 10, STRATEGY, only_recalls=True)) == {recall}
    assert record_ids(repo.vector_search(basis(2), filters, 10, STRATEGY, MODEL)) == {recall, complaint}
    assert record_ids(repo.vector_search(basis(2), filters, 10, STRATEGY, MODEL, only_recalls=True)) == {
        recall
    }
    # without any filter the restriction works on its own too
    assert complaint not in record_ids(
        repo.fulltext_search(token, Filters(), 10, STRATEGY, only_recalls=True)
    )


def test_FR_RET_02_vehicle_pairs_lists_every_make_and_model_once(
    corpus: Corpus, repo: ChunkRepository
) -> None:
    sfx = corpus.suffix
    corpus.add_record(f"TEST-{sfx}-V1", f"PAIR{sfx}", "ALPHA", 2020)
    corpus.add_record(
        f"TEST-{sfx}-V2", f"PAIR{sfx}", "ALPHA", 2021, extra_vehicles=[(f"PAIR{sfx}", "BETA", 2021)]
    )
    pairs = repo.vehicle_pairs()
    assert pairs.count((f"PAIR{sfx}", "ALPHA")) == 1
    assert (f"PAIR{sfx}", "BETA") in pairs


def test_FR_RET_03_vehicle_lines_give_the_full_vehicle_list_of_a_record(
    corpus: Corpus, repo: ChunkRepository
) -> None:
    sfx = corpus.suffix
    rid = corpus.add_record(
        f"TEST-{sfx}-L1",
        f"LIST{sfx}",
        "ALPHA",
        2020,
        extra_vehicles=[(f"LIST{sfx}", "ALPHA", 2021), (f"LIST{sfx}", "BETA", 2022)],
    )
    other = corpus.add_record(f"TEST-{sfx}-L2", f"LIST{sfx}", "GAMMA", 2023)
    lines = repo.vehicle_lines([rid, other, "recall:does-not-exist"])
    assert set(lines) == {rid, other}
    assert lines[rid].count(";") == 1  # two models
    assert "Alpha 2020, 2021" in lines[rid]
    assert "Beta 2022" in lines[rid]
    assert repo.vehicle_lines([]) == {}


def test_FR_GEN_06_count_selection_counts_distinct_records_of_a_kind_for_make_model_and_years(
    corpus: Corpus, repo: ChunkRepository
) -> None:
    sfx = corpus.suffix
    make = f"SEL{sfx}"
    corpus.add_record(f"TEST-{sfx}-S1", make, "ALPHA", 2021, extra_vehicles=[(make, "ALPHA", 2022)])
    corpus.add_record(f"TEST-{sfx}-S2", make, "BETA", 2021)
    corpus.add_record(f"TEST-{sfx}-S3", make, "ALPHA", 2023)
    corpus.add_record(f"TEST-{sfx}-S4", make, "ALPHA", 2021, kind="complaint")

    assert repo.count_selection(make, None, 2021, 2021, "recall")[0] == 2  # S1 (once) and S2
    assert repo.count_selection(make, None, 2021, 2021, None)[0] == 3  # plus the complaint
    assert repo.count_selection(make, "ALPHA", 2021, 2022, "recall")[0] == 1
    assert repo.count_selection(make, None, None, None, "complaint")[0] == 1
    assert repo.count_selection(make, "ALPHA", None, None, "recall")[1:] == (
        make.title(),
        "Alpha",
    )  # display names
    assert repo.count_selection(make, None, None, None, "recall")[2] is None  # no model asked, no model name
    assert repo.count_selection(f"NOPE{sfx}", None, None, None, None)[0] == 0


def test_FR_GEN_06_count_facts_counts_recalls_complaints_and_affected_vehicles(
    corpus: Corpus, repo: ChunkRepository
) -> None:
    sfx = corpus.suffix
    make = f"CNT{sfx}"
    r1 = corpus.add_record(f"TEST-{sfx}-C1", make, "ALPHA", 2021, extra_vehicles=[(make, "ALPHA", 2022)])
    r2 = corpus.add_record(f"TEST-{sfx}-C2", make, "BETA", 2021)
    corpus.add_record(f"TEST-{sfx}-C3", make, "ALPHA", 2021, kind="complaint")
    corpus.conn.execute("UPDATE records SET potentially_affected = 1000 WHERE id = %s", (r1,))
    corpus.conn.execute(
        "UPDATE records SET potentially_affected = 250, report_date = '2022-03-01' WHERE id = %s", (r2,)
    )

    facts = repo.count_facts(make, None, 2021, 2021, None, None)
    assert (facts.recalls, facts.complaints, facts.affected) == (2, 1, 1250)  # C1 once, not per vehicle
    assert facts.make_display == make.title() and facts.model_display is None
    alpha = repo.count_facts(make, "ALPHA", None, None, None, None)
    assert (alpha.recalls, alpha.complaints, alpha.model_display) == (1, 1, "Alpha")
    reported_2022 = repo.count_facts(make, None, None, None, 2022, 2022)  # by report year, not model year
    assert (reported_2022.recalls, reported_2022.affected) == (1, 250)
    assert repo.count_facts(f"NOPE{sfx}", None, None, None, None, None)[:3] == (0, 0, 0)
