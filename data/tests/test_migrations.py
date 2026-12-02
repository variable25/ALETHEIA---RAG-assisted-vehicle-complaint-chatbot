"""Migration tests for revision 0001_initial (SRS 6.5, NFR-SEC-03, FR-ADM-02, FR-ADM-04).

They run against a real PostgreSQL 16 + pgvector instance, connecting as the owner role from the
POSTGRES_* environment variables (a `.env` file in the repository root is read for any variable that is
not already set). They are skipped when the database is not reachable. Every test ends with the schema at
`head`. The destructive tests (downgrade) are skipped when the database already holds ingested data.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg import errors

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = REPO_ROOT / "data" / "alembic.ini"

EXPECTED_TABLES = {
    "ingestion_runs",
    "raw_files",
    "rejected_rows",
    "records",
    "record_vehicles",
    "record_components",
    "chunks",
    "embeddings",
    "pipeline_configs",
    "conversations",
    "messages",
    "feedback",
    "eval_runs",
    "eval_results",
    "rate_limit_buckets",
    "login_attempts",
    "llm_costs_daily",
}

EXPECTED_INDEXES = {
    "one_running_ingestion",
    "raw_files_url_time",
    "record_vehicles_filter",
    "record_components_filter",
    "chunks_tsv",
    "chunks_record",
    "embeddings_bge_m3_hnsw",
    "one_active_config",
    "conversations_session",
    "messages_conversation",
    "login_attempts_ip",
}

SOURCE_TABLES = ("records", "record_vehicles", "record_components", "chunks", "embeddings")
INGEST_WRITE_TABLES = (*SOURCE_TABLES, "ingestion_runs", "raw_files", "rejected_rows")
API_WRITE_TABLES = (
    "conversations",
    "messages",
    "feedback",
    "eval_runs",
    "eval_results",
    "rate_limit_buckets",
    "login_attempts",
    "llm_costs_daily",
)


# --------------------------------------------------------------------------------------------
# Helpers and fixtures
# --------------------------------------------------------------------------------------------


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


def _connect(user: str | None = None, password: str | None = None) -> psycopg.Connection:
    return psycopg.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        dbname=os.environ["POSTGRES_DB"],
        user=user or os.environ["POSTGRES_USER"],
        password=password or os.environ["POSTGRES_PASSWORD"],
        connect_timeout=3,
    )


@pytest.fixture(scope="module", autouse=True)
def db_env() -> Iterator[None]:
    """Make the POSTGRES_* variables available and skip the module if the database is unreachable."""
    with pytest.MonkeyPatch.context() as patch:
        for key, value in _read_dotenv(REPO_ROOT / ".env").items():
            if key not in os.environ:
                patch.setenv(key, value)
        required = (
            "POSTGRES_DB",
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
            "ALETHEIA_API_DB_PASSWORD",
            "ALETHEIA_INGEST_DB_PASSWORD",
        )
        missing = [name for name in required if not os.environ.get(name)]
        if missing:
            pytest.skip(f"database environment not configured: {', '.join(missing)}")
        try:
            with _connect():
                pass
        except psycopg.OperationalError as exc:
            pytest.skip(f"PostgreSQL not reachable: {exc}")
        yield


@pytest.fixture
def alembic_config() -> Config:
    return Config(str(ALEMBIC_INI))


@pytest.fixture
def migrated(alembic_config: Config) -> None:
    command.upgrade(alembic_config, "head")


@pytest.fixture
def owner(migrated: None) -> Iterator[psycopg.Connection]:
    """Owner connection inside a transaction that is always rolled back."""
    conn = _connect()
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()


_DATA_TABLES = (
    "ingestion_runs",
    "records",
    "conversations",
    "messages",
    "feedback",
    "eval_runs",
    "pipeline_configs",
    "llm_costs_daily",
)


_SHARED_ROLE_DEPENDENCIES = """
    SELECT DISTINCT db.datname
    FROM pg_shdepend d
    JOIN pg_roles r ON r.oid = d.refobjid AND d.refclassid = 'pg_authid'::regclass
    JOIN pg_database db ON db.oid = d.dbid
    WHERE r.rolname IN ('aletheia_api', 'aletheia_ingest')
      AND db.datname <> current_database()
"""


def _skip_if_roles_used_elsewhere() -> None:
    """DB roles are server-wide. A downgrade drops them, which fails while another database on the same
    server (a scratch or second migrated copy) still has objects or grants that depend on them."""
    with _connect() as conn:
        others = sorted(row[0] for row in conn.execute(_SHARED_ROLE_DEPENDENCIES).fetchall())
    if others:
        pytest.skip(
            "roles aletheia_api / aletheia_ingest are also used by database(s) "
            f"{', '.join(others)} on this server; a downgrade here cannot drop them"
        )


def _skip_if_data_present() -> None:
    """Never run a destructive downgrade against a database that holds real data, or one whose roles are
    shared with another database on the server."""
    _skip_if_roles_used_elsewhere()
    with _connect() as conn:
        exists = conn.execute("SELECT to_regclass('public.ingestion_runs') IS NOT NULL").fetchone()
        if exists and exists[0]:
            for table in _DATA_TABLES:
                found = conn.execute(f"SELECT EXISTS (SELECT 1 FROM {table})").fetchone()
                if found and found[0]:
                    pytest.skip(f"{table} holds data; refusing to run a destructive downgrade")


def _tables(conn: psycopg.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' AND table_name <> 'alembic_version'"
    ).fetchall()
    return {r[0] for r in rows}


def _roles(conn: psycopg.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT rolname FROM pg_roles WHERE rolname IN ('aletheia_api', 'aletheia_ingest')"
    ).fetchall()
    return {r[0] for r in rows}


def _table_priv(conn: psycopg.Connection, role: str, table: str, priv: str) -> bool:
    row = conn.execute("SELECT has_table_privilege(%s, %s, %s)", (role, f"public.{table}", priv)).fetchone()
    assert row is not None
    return bool(row[0])


def _column_priv(conn: psycopg.Connection, role: str, table: str, column: str, priv: str) -> bool:
    row = conn.execute(
        "SELECT has_column_privilege(%s, %s, %s, %s)", (role, f"public.{table}", column, priv)
    ).fetchone()
    assert row is not None
    return bool(row[0])


def _insert_run(conn: psycopg.Connection, status: str = "success") -> str:
    row = conn.execute(
        "INSERT INTO ingestion_runs (scope, status, finished_at) "
        "VALUES ('{}', %s, CASE WHEN %s = 'running' THEN NULL ELSE now() END) RETURNING id",
        (status, status),
    ).fetchone()
    assert row is not None
    return str(row[0])


def _insert_recall(
    conn: psycopg.Connection, run_id: str, source_id: str = "23V456000", **overrides: object
) -> None:
    values: dict[str, object] = {
        "id": f"recall:{source_id}",
        "type": "recall",
        "source_id": source_id,
        "report_date": "2023-08-01",
        "defect_summary": "Brake hose may leak.",
        **overrides,
    }
    conn.execute(
        "INSERT INTO records (id, type, source_id, title, vehicle_summary, body_text, content_hash, "
        "report_date, defect_summary, source_file, retrieved_at, last_ingestion_run_id) "
        "VALUES (%(id)s, %(type)s, %(source_id)s, 'Brake hose', 'Ford F-150 · 2022', 'body', "
        "repeat('a', 64), "
        "%(report_date)s, %(defect_summary)s, 'FLAT_RCL_POST_2010.zip', now(), %(run)s)",
        {**values, "run": run_id},
    )


def _violates(conn: psycopg.Connection, exc_type: type[Exception], constraint: str | None, action) -> None:
    """Run `action` in a savepoint and expect a specific constraint violation."""
    with pytest.raises(exc_type) as info, conn.transaction():
        action()
    if constraint is not None:
        assert info.value.diag.constraint_name == constraint  # type: ignore[attr-defined]


# --------------------------------------------------------------------------------------------
# Migration cycle
# --------------------------------------------------------------------------------------------


def test_NFR_SEC_03_upgrade_downgrade_upgrade_cycle(alembic_config: Config) -> None:
    command.upgrade(alembic_config, "head")
    _skip_if_data_present()

    command.downgrade(alembic_config, "base")
    with _connect() as conn:
        assert _tables(conn) == set()
        assert _roles(conn) == set()
        leftover = conn.execute(
            "SELECT count(*) FROM pg_type t JOIN pg_namespace n ON n.oid = t.typnamespace "
            "WHERE n.nspname = 'public' AND t.typtype = 'e'"
        ).fetchone()
        assert leftover == (0,)
        view = conn.execute("SELECT to_regclass('public.config_usage')").fetchone()
        assert view == (None,)
        ext = conn.execute("SELECT count(*) FROM pg_extension WHERE extname = 'vector'").fetchone()
        assert ext == (0,)

    command.upgrade(alembic_config, "head")
    with _connect() as conn:
        assert _tables(conn) == EXPECTED_TABLES
        assert _roles(conn) == {"aletheia_api", "aletheia_ingest"}


def test_NFR_SEC_03_role_creation_is_idempotent(alembic_config: Config) -> None:
    """A role that already exists (cluster-wide) must not make the migration fail."""
    command.upgrade(alembic_config, "head")
    _skip_if_data_present()
    command.downgrade(alembic_config, "base")
    with _connect() as conn:
        conn.execute("CREATE ROLE aletheia_api LOGIN")
        conn.commit()

    command.upgrade(alembic_config, "head")

    with _connect() as conn:
        assert _roles(conn) == {"aletheia_api", "aletheia_ingest"}
    # The password was set: the API role can log in with the configured password.
    with _connect("aletheia_api", os.environ["ALETHEIA_API_DB_PASSWORD"]) as api:
        assert api.execute("SELECT 1").fetchone() == (1,)


def test_NFR_SEC_03_missing_role_password_fails_clearly(
    alembic_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    command.upgrade(alembic_config, "head")
    _skip_if_data_present()
    command.downgrade(alembic_config, "base")

    monkeypatch.delenv("ALETHEIA_API_DB_PASSWORD")
    with pytest.raises(RuntimeError, match="ALETHEIA_API_DB_PASSWORD"):
        command.upgrade(alembic_config, "head")
    # The failed upgrade rolled back completely: nothing is left behind.
    with _connect() as conn:
        assert _tables(conn) == set()

    monkeypatch.undo()
    for key, value in _read_dotenv(REPO_ROOT / ".env").items():
        monkeypatch.setenv(key, os.environ.get(key, value))
    command.upgrade(alembic_config, "head")


# --------------------------------------------------------------------------------------------
# Objects
# --------------------------------------------------------------------------------------------


def test_NFR_SEC_03_all_tables_view_and_types_exist(owner: psycopg.Connection) -> None:
    assert _tables(owner) == EXPECTED_TABLES
    view = owner.execute("SELECT to_regclass('public.config_usage')").fetchone()
    assert view is not None and view[0] is not None
    types = {
        r[0]
        for r in owner.execute(
            "SELECT typname FROM pg_type t JOIN pg_namespace n ON n.oid = t.typnamespace "
            "WHERE n.nspname = 'public' AND t.typtype = 'e'"
        ).fetchall()
    }
    assert types == {
        "record_type",
        "run_status",
        "message_role",
        "answer_type",
        "rating_value",
        "eval_status",
    }


def test_NFR_SEC_03_all_indexes_exist(owner: psycopg.Connection) -> None:
    indexes = {r[0] for r in owner.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")}
    assert EXPECTED_INDEXES <= indexes


def test_FR_ADM_02_one_running_ingestion_index_is_partial_unique(owner: psycopg.Connection) -> None:
    row = owner.execute(
        "SELECT indexdef FROM pg_indexes WHERE indexname = 'one_running_ingestion'"
    ).fetchone()
    assert row is not None
    assert "UNIQUE" in row[0] and "running" in row[0]


def test_FR_ADM_04_one_active_config_index_is_partial_unique(owner: psycopg.Connection) -> None:
    row = owner.execute("SELECT indexdef FROM pg_indexes WHERE indexname = 'one_active_config'").fetchone()
    assert row is not None
    assert "UNIQUE" in row[0] and "is_active" in row[0]


def test_FR_ING_08_hnsw_partial_index_uses_contract_parameters(owner: psycopg.Connection) -> None:
    row = owner.execute(
        "SELECT indexdef FROM pg_indexes WHERE indexname = 'embeddings_bge_m3_hnsw'"
    ).fetchone()
    assert row is not None
    definition = row[0]
    assert "USING hnsw" in definition
    assert "halfvec_cosine_ops" in definition
    assert "m='16'" in definition and "ef_construction='64'" in definition
    assert "embedding_model = 'bge-m3'" in definition


def test_FR_ING_08_gin_index_on_chunks_tsv(owner: psycopg.Connection) -> None:
    row = owner.execute("SELECT indexdef FROM pg_indexes WHERE indexname = 'chunks_tsv'").fetchone()
    assert row is not None and "USING gin (tsv)" in row[0]


def test_FR_ING_08_vector_column_is_halfvec_1024(owner: psycopg.Connection) -> None:
    row = owner.execute(
        "SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a "
        "WHERE a.attrelid = 'public.embeddings'::regclass AND a.attname = 'vector'"
    ).fetchone()
    assert row == ("halfvec(1024)",)


# --------------------------------------------------------------------------------------------
# Constraints
# --------------------------------------------------------------------------------------------


def test_FR_ING_02_recall_without_defect_summary_is_rejected(owner: psycopg.Connection) -> None:
    run_id = _insert_run(owner)
    _violates(
        owner,
        errors.CheckViolation,
        "recall_fields",
        lambda: _insert_recall(owner, run_id, defect_summary=None),
    )


def test_FR_ING_02_recall_without_report_date_is_rejected(owner: psycopg.Connection) -> None:
    run_id = _insert_run(owner)
    _violates(
        owner,
        errors.CheckViolation,
        "recall_fields",
        lambda: _insert_recall(owner, run_id, report_date=None),
    )


def test_FR_ING_02_complaint_without_narrative_is_rejected(owner: psycopg.Connection) -> None:
    run_id = _insert_run(owner)

    def insert() -> None:
        owner.execute(
            "INSERT INTO records (id, type, source_id, title, vehicle_summary, body_text, content_hash, "
            "source_file, retrieved_at, last_ingestion_run_id) "
            "VALUES ('complaint:11633472', 'complaint', '11633472', 't', 'v', 'b', repeat('a', 64), "
            "'COMPLAINTS_RECEIVED_2020-2024.zip', now(), %s)",
            (run_id,),
        )

    _violates(owner, errors.CheckViolation, "complaint_fields", insert)


def test_FR_ING_03_record_id_must_match_type_and_source_id(owner: psycopg.Connection) -> None:
    run_id = _insert_run(owner)
    _violates(
        owner,
        errors.CheckViolation,
        "id_matches_type",
        lambda: _insert_recall(owner, run_id, id="complaint:23V456000"),
    )


def test_FR_ING_03_record_is_unique_per_type_and_source_id(owner: psycopg.Connection) -> None:
    run_id = _insert_run(owner)
    _insert_recall(owner, run_id)
    _violates(owner, errors.UniqueViolation, None, lambda: _insert_recall(owner, run_id))


def test_FR_ING_09_finished_run_needs_finished_at(owner: psycopg.Connection) -> None:
    def insert() -> None:
        owner.execute("INSERT INTO ingestion_runs (scope, status) VALUES ('{}', 'success')")

    _violates(owner, errors.CheckViolation, "finished_when_done", insert)


def test_FR_ADM_02_second_running_ingestion_is_rejected(owner: psycopg.Connection) -> None:
    if owner.execute("SELECT count(*) FROM ingestion_runs WHERE status = 'running'").fetchone() != (0,):
        pytest.skip("a real ingestion run is active")
    _insert_run(owner, "running")
    _violates(
        owner,
        errors.UniqueViolation,
        "one_running_ingestion",
        lambda: _insert_run(owner, "running"),
    )
    # Finished runs are unlimited.
    _insert_run(owner, "success")
    _insert_run(owner, "success")


def test_FR_ADM_04_second_active_config_is_rejected(owner: psycopg.Connection) -> None:
    if owner.execute("SELECT count(*) FROM pipeline_configs WHERE is_active").fetchone() != (0,):
        pytest.skip("a real active config exists")

    def insert(version: int, active: bool) -> None:
        owner.execute(
            "INSERT INTO pipeline_configs (name, version, settings, file_path, file_sha256, is_active) "
            "VALUES ('default', %s, '{}', 'model/configs/default.yaml', repeat('b', 64), %s)",
            (version, active),
        )

    insert(1, True)
    insert(2, False)
    _violates(owner, errors.UniqueViolation, "one_active_config", lambda: insert(3, True))


def test_FR_ING_06_chunk_offsets_must_be_valid(owner: psycopg.Connection) -> None:
    run_id = _insert_run(owner)
    _insert_recall(owner, run_id)

    def insert(start: int, end: int) -> None:
        owner.execute(
            "INSERT INTO chunks (record_id, chunking_strategy, chunk_index, text, start_offset, "
            "end_offset, token_count) "
            "VALUES ('recall:23V456000', 'default-v1', 0, 'x', %s, %s, 1)",
            (start, end),
        )

    _violates(owner, errors.CheckViolation, "offsets_valid", lambda: insert(5, 5))
    _violates(owner, errors.CheckViolation, "offsets_valid", lambda: insert(-1, 5))


def test_FR_ING_07_record_children_and_embedding_cascade_on_delete(owner: psycopg.Connection) -> None:
    run_id = _insert_run(owner)
    _insert_recall(owner, run_id)
    owner.execute(
        "INSERT INTO record_vehicles (record_id, make, make_display, model, model_display, model_year) "
        "VALUES ('recall:23V456000', 'FORD', 'Ford', 'F-150', 'F-150', 2022)"
    )
    owner.execute(
        "INSERT INTO record_components (record_id, component, component_raw) "
        "VALUES ('recall:23V456000', 'Brakes', 'SERVICE BRAKES, HYDRAULIC')"
    )
    chunk = owner.execute(
        "INSERT INTO chunks (record_id, chunking_strategy, chunk_index, text, start_offset, "
        "end_offset, token_count) "
        "VALUES ('recall:23V456000', 'default-v1', 0, 'Brake hose may leak.', 0, 20, 5) "
        "RETURNING id, tsv::text"
    ).fetchone()
    assert chunk is not None
    assert "brake" in chunk[1]  # generated tsvector column works
    owner.execute(
        "INSERT INTO embeddings (chunk_id, embedding_model, vector) "
        "VALUES (%s, 'bge-m3', (array_fill(0.1::real, ARRAY[1024])::vector)::halfvec)",
        (chunk[0],),
    )

    owner.execute("DELETE FROM records WHERE id = 'recall:23V456000'")

    # Count only this record's rows: the development database may hold a real load.
    for table in ("record_vehicles", "record_components", "chunks"):
        assert owner.execute(
            f"SELECT count(*) FROM {table} WHERE record_id = 'recall:23V456000'"
        ).fetchone() == (0,)
    assert owner.execute("SELECT count(*) FROM embeddings WHERE chunk_id = %s", (chunk[0],)).fetchone() == (
        0,
    )


def test_NFR_PRIV_02_deleting_a_conversation_keeps_feedback(owner: psycopg.Connection) -> None:
    conversation = owner.execute(
        "INSERT INTO conversations (session_id, title) VALUES ('s1', 'Hello') RETURNING id"
    ).fetchone()
    assert conversation is not None
    message = owner.execute(
        "INSERT INTO messages (conversation_id, role, text, answer_type) "
        "VALUES (%s, 'assistant', 'Hi', 'small_talk') RETURNING id",
        (conversation[0],),
    ).fetchone()
    assert message is not None
    feedback = owner.execute(
        "INSERT INTO feedback (message_id, rating) VALUES (%s, 'up') RETURNING id", (message[0],)
    ).fetchone()
    assert feedback is not None

    owner.execute("DELETE FROM conversations WHERE id = %s", (conversation[0],))

    row = owner.execute(
        "SELECT rating::text, message_id FROM feedback WHERE id = %s", (feedback[0],)
    ).fetchone()
    assert row == ("up", None)


def test_FR_ADM_04_config_usage_view_reports_immutable(owner: psycopg.Connection) -> None:
    config = owner.execute(
        "INSERT INTO pipeline_configs (name, version, settings, file_path, file_sha256) "
        "VALUES ('usage-test', 1, '{}', 'model/configs/x.yaml', repeat('c', 64)) RETURNING id"
    ).fetchone()
    assert config is not None
    before = owner.execute("SELECT eval_runs, immutable FROM config_usage WHERE id = %s", config).fetchone()
    assert before == (0, False)
    owner.execute(
        "INSERT INTO eval_runs (config_id, test_set_version, prompt_versions, model_names) "
        "VALUES (%s, 'v1', '{}', '{}')",
        config,
    )
    after = owner.execute("SELECT eval_runs, immutable FROM config_usage WHERE id = %s", config).fetchone()
    assert after == (1, True)


# --------------------------------------------------------------------------------------------
# Roles and privileges (NFR-SEC-03)
# --------------------------------------------------------------------------------------------


def test_NFR_SEC_03_roles_exist_and_are_unprivileged_logins(owner: psycopg.Connection) -> None:
    rows = owner.execute(
        "SELECT rolname, rolcanlogin, rolsuper, rolcreatedb, rolcreaterole, rolreplication "
        "FROM pg_roles WHERE rolname IN ('aletheia_api', 'aletheia_ingest') ORDER BY rolname"
    ).fetchall()
    assert rows == [
        ("aletheia_api", True, False, False, False, False),
        ("aletheia_ingest", True, False, False, False, False),
    ]


@pytest.mark.parametrize("table", SOURCE_TABLES)
def test_NFR_SEC_03_api_role_cannot_modify_source_data(owner: psycopg.Connection, table: str) -> None:
    assert _table_priv(owner, "aletheia_api", table, "SELECT")
    for privilege in ("INSERT", "UPDATE", "DELETE", "TRUNCATE"):
        assert not _table_priv(owner, "aletheia_api", table, privilege), f"api has {privilege} on {table}"


def test_NFR_SEC_03_api_role_cannot_modify_records_when_connected(owner: psycopg.Connection) -> None:
    with _connect("aletheia_api", os.environ["ALETHEIA_API_DB_PASSWORD"]) as api:
        assert api.execute("SELECT count(*) FROM records").fetchone() is not None
        for statement in (
            "DELETE FROM records",
            "UPDATE records SET title = 'x'",
            "DELETE FROM chunks",
            "DELETE FROM embeddings",
        ):
            with pytest.raises(errors.InsufficientPrivilege):
                api.execute(statement)
            api.rollback()


def test_NFR_SEC_03_api_role_ingestion_runs_privileges(owner: psycopg.Connection) -> None:
    assert _table_priv(owner, "aletheia_api", "ingestion_runs", "SELECT")
    assert _table_priv(owner, "aletheia_api", "ingestion_runs", "INSERT")
    assert not _table_priv(owner, "aletheia_api", "ingestion_runs", "UPDATE")
    assert not _table_priv(owner, "aletheia_api", "ingestion_runs", "DELETE")
    # D-33 (revision 0002): the API may only ask for a cancel; it cannot change the status itself.
    assert _column_priv(owner, "aletheia_api", "ingestion_runs", "cancel_requested_at", "UPDATE")
    assert not _column_priv(owner, "aletheia_api", "ingestion_runs", "status", "UPDATE")
    for column in ("finished_at", "counts", "error", "scope", "stage_timings", "tokens"):
        assert not _column_priv(owner, "aletheia_api", "ingestion_runs", column, "UPDATE"), column


@pytest.mark.parametrize("table", ["raw_files", "rejected_rows"])
def test_NFR_SEC_03_api_role_has_no_access_to_raw_files_and_rejected_rows(
    owner: psycopg.Connection, table: str
) -> None:
    for privilege in ("SELECT", "INSERT", "UPDATE", "DELETE"):
        assert not _table_priv(owner, "aletheia_api", table, privilege)


@pytest.mark.parametrize("table", API_WRITE_TABLES)
def test_NFR_SEC_03_api_role_owns_platform_tables(owner: psycopg.Connection, table: str) -> None:
    for privilege in ("SELECT", "INSERT", "UPDATE", "DELETE"):
        assert _table_priv(owner, "aletheia_api", table, privilege), f"api lacks {privilege} on {table}"


def test_FR_ADM_04_api_role_pipeline_configs_privileges(owner: psycopg.Connection) -> None:
    assert _table_priv(owner, "aletheia_api", "pipeline_configs", "SELECT")
    assert _table_priv(owner, "aletheia_api", "pipeline_configs", "INSERT")
    assert not _table_priv(owner, "aletheia_api", "pipeline_configs", "UPDATE")
    assert not _table_priv(owner, "aletheia_api", "pipeline_configs", "DELETE")
    assert _column_priv(owner, "aletheia_api", "pipeline_configs", "is_active", "UPDATE")
    for column in ("name", "version", "settings", "file_path", "file_sha256"):
        assert not _column_priv(owner, "aletheia_api", "pipeline_configs", column, "UPDATE"), column


@pytest.mark.parametrize("table", INGEST_WRITE_TABLES)
def test_NFR_SEC_03_ingest_role_can_write_pipeline_tables(owner: psycopg.Connection, table: str) -> None:
    for privilege in ("SELECT", "INSERT", "UPDATE", "DELETE"):
        assert _table_priv(owner, "aletheia_ingest", table, privilege), f"ingest lacks {privilege} on {table}"


def test_NFR_SEC_03_ingest_role_cannot_touch_platform_tables(owner: psycopg.Connection) -> None:
    assert _table_priv(owner, "aletheia_ingest", "pipeline_configs", "SELECT")
    for privilege in ("INSERT", "UPDATE", "DELETE"):
        assert not _table_priv(owner, "aletheia_ingest", "pipeline_configs", privilege)
    for table in API_WRITE_TABLES:
        for privilege in ("SELECT", "INSERT", "UPDATE", "DELETE"):
            assert not _table_priv(owner, "aletheia_ingest", table, privilege), (
                f"ingest has {privilege} on {table}"
            )


def test_NFR_SEC_03_ingest_role_can_write_records_when_connected(owner: psycopg.Connection) -> None:
    with _connect("aletheia_ingest", os.environ["ALETHEIA_INGEST_DB_PASSWORD"]) as ingest:
        run = ingest.execute(
            "INSERT INTO ingestion_runs (scope, status, finished_at) "
            "VALUES ('{}', 'success', now()) RETURNING id"
        ).fetchone()
        assert run is not None
        _insert_recall(ingest, str(run[0]))
        ingest.execute("UPDATE records SET title = 'changed' WHERE id = 'recall:23V456000'")
        ingest.execute("DELETE FROM records WHERE id = 'recall:23V456000'")
        with pytest.raises(errors.InsufficientPrivilege):
            ingest.execute("INSERT INTO conversations (session_id, title) VALUES ('s', 't')")
        ingest.rollback()


def test_NFR_SEC_03_roles_cannot_create_objects_or_alter_schema(owner: psycopg.Connection) -> None:
    for role in ("aletheia_api", "aletheia_ingest"):
        row = owner.execute("SELECT has_schema_privilege(%s, 'public', 'CREATE')", (role,)).fetchone()
        assert row == (False,)
        row = owner.execute("SELECT has_schema_privilege(%s, 'public', 'USAGE')", (role,)).fetchone()
        assert row == (True,)


def test_FR_ADM_02_cancel_requested_at_is_a_nullable_timestamptz_column(owner: psycopg.Connection) -> None:
    row = owner.execute(
        "SELECT data_type, is_nullable FROM information_schema.columns "
        "WHERE table_name = 'ingestion_runs' AND column_name = 'cancel_requested_at'"
    ).fetchone()
    assert row == ("timestamp with time zone", "YES")


def test_FR_ADM_02_the_api_role_can_request_a_cancel_but_not_finish_a_run(owner: psycopg.Connection) -> None:
    run_id = _insert_run(owner, "running")
    owner.execute("SET LOCAL ROLE aletheia_api")
    updated = owner.execute(
        "UPDATE ingestion_runs SET cancel_requested_at = now() WHERE id = %s AND status = 'running'",
        (run_id,),
    )
    assert updated.rowcount == 1
    with pytest.raises(errors.InsufficientPrivilege):
        owner.execute("UPDATE ingestion_runs SET status = 'cancelled' WHERE id = %s", (run_id,))
