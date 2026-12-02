"""Initial schema: tables, indexes, view, roles and grants.

Implements docs/technical/db-schema.md section 3 (DDL) and section 5 (roles and privileges), SRS 6.5,
NFR-SEC-03. The connecting user is the owner role (aletheia_owner) and is not created here. The two
application roles, aletheia_ingest and aletheia_api, are created idempotently with the passwords from
ALETHEIA_INGEST_DB_PASSWORD and ALETHEIA_API_DB_PASSWORD.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-01
"""

import os
from collections.abc import Sequence

from alembic import op
from psycopg import sql

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

INGEST_ROLE = "aletheia_ingest"
API_ROLE = "aletheia_api"


def _execute(statement: str) -> None:
    """Run one SQL statement as-is (no bind-parameter parsing, so colons in SQL text are harmless)."""
    op.get_bind().exec_driver_sql(statement)


# ---------------------------------------------------------------------------------------------
# DDL (db-schema.md section 3)
# ---------------------------------------------------------------------------------------------

_EXTENSIONS_AND_TYPES = (
    "CREATE EXTENSION IF NOT EXISTS vector",
    "CREATE TYPE record_type    AS ENUM ('recall', 'complaint')",
    "CREATE TYPE run_status     AS ENUM "
    "('running', 'success', 'partial', 'failed', 'no_change', 'cancelled')",
    "CREATE TYPE message_role   AS ENUM ('user', 'assistant')",
    "CREATE TYPE answer_type    AS ENUM ('answer', 'refusal', 'small_talk', 'error')",
    "CREATE TYPE rating_value   AS ENUM ('up', 'down')",
    "CREATE TYPE eval_status    AS ENUM ('running', 'success', 'failed')",
)

_INGESTION_BOOKKEEPING = (
    """
    CREATE TABLE ingestion_runs (
        id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        scope               jsonb       NOT NULL,
        status              run_status  NOT NULL DEFAULT 'running',
        started_at          timestamptz NOT NULL DEFAULT now(),
        finished_at         timestamptz,
        stage_timings       jsonb       NOT NULL DEFAULT '{}',
        counts              jsonb       NOT NULL DEFAULT '{}',
        unmapped_components text[]      NOT NULL DEFAULT '{}',
        pii_replacements    integer     NOT NULL DEFAULT 0,
        tokens              bigint      NOT NULL DEFAULT 0,
        cost_eur            numeric(8,4) NOT NULL DEFAULT 0,
        error               text,
        CONSTRAINT finished_when_done CHECK (status = 'running' OR finished_at IS NOT NULL)
    )
    """,
    # Only one run at a time (FR-ADM-02)
    "CREATE UNIQUE INDEX one_running_ingestion ON ingestion_runs ((true)) WHERE status = 'running'",
    """
    CREATE TABLE raw_files (
        id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        run_id        uuid NOT NULL REFERENCES ingestion_runs(id) ON DELETE CASCADE,
        source_url    text NOT NULL,
        local_path    text NOT NULL,
        sha256        char(64) NOT NULL,
        size_bytes    bigint NOT NULL,
        downloaded_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    # "unchanged since last run?" (FR-ING-01)
    "CREATE INDEX raw_files_url_time ON raw_files (source_url, downloaded_at DESC)",
    """
    CREATE TABLE rejected_rows (
        run_id      uuid    NOT NULL REFERENCES ingestion_runs(id) ON DELETE CASCADE,
        file_name   text    NOT NULL,
        row_number  integer NOT NULL,
        field       text,
        reason      text    NOT NULL,
        PRIMARY KEY (run_id, file_name, row_number)
    )
    """,
)

_SOURCE_RECORDS = (
    """
    CREATE TABLE records (
        id                    text PRIMARY KEY,
        type                  record_type NOT NULL,
        source_id             text NOT NULL,
        title                 text NOT NULL,
        vehicle_summary       text NOT NULL,
        body_text             text NOT NULL,
        content_hash          char(64) NOT NULL,
        report_date           date,
        manufacturer          text,
        defect_summary        text,
        consequence           text,
        remedy                text,
        potentially_affected  integer,
        incident_date         date,
        complaint_date        date,
        narrative             text,
        crash                 boolean,
        fire                  boolean,
        injuries              smallint,
        deaths                smallint,
        source_file           text NOT NULL,
        retrieved_at          timestamptz NOT NULL,
        last_ingestion_run_id uuid NOT NULL REFERENCES ingestion_runs(id),
        created_at            timestamptz NOT NULL DEFAULT now(),
        updated_at            timestamptz NOT NULL DEFAULT now(),
        CONSTRAINT uq_record_source UNIQUE (type, source_id),
        CONSTRAINT id_matches_type CHECK (id = type::text || ':' || source_id),
        CONSTRAINT recall_fields CHECK (
            type <> 'recall' OR (report_date IS NOT NULL AND defect_summary IS NOT NULL)
        ),
        CONSTRAINT complaint_fields CHECK (type <> 'complaint' OR narrative IS NOT NULL)
    )
    """,
    """
    CREATE TABLE record_vehicles (
        record_id    text     NOT NULL REFERENCES records(id) ON DELETE CASCADE,
        make         text     NOT NULL,
        make_display text     NOT NULL,
        model        text     NOT NULL,
        model_display text    NOT NULL,
        model_year   smallint NOT NULL CHECK (model_year BETWEEN 1950 AND 2100),
        PRIMARY KEY (record_id, make, model, model_year)
    )
    """,
    "CREATE INDEX record_vehicles_filter ON record_vehicles (make, model, model_year)",
    """
    CREATE TABLE record_components (
        record_id     text NOT NULL REFERENCES records(id) ON DELETE CASCADE,
        component     text NOT NULL,
        component_raw text NOT NULL,
        PRIMARY KEY (record_id, component_raw)
    )
    """,
    "CREATE INDEX record_components_filter ON record_components (component)",
)

_CHUNKS_AND_EMBEDDINGS = (
    """
    CREATE TABLE chunks (
        id                uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        record_id         text    NOT NULL REFERENCES records(id) ON DELETE CASCADE,
        chunking_strategy text    NOT NULL,
        chunk_index       integer NOT NULL,
        text              text    NOT NULL,
        start_offset      integer NOT NULL,
        end_offset        integer NOT NULL,
        token_count       integer NOT NULL,
        tsv               tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
        CONSTRAINT uq_chunk UNIQUE (record_id, chunking_strategy, chunk_index),
        CONSTRAINT offsets_valid CHECK (start_offset >= 0 AND end_offset > start_offset)
    )
    """,
    "CREATE INDEX chunks_tsv ON chunks USING gin (tsv)",
    "CREATE INDEX chunks_record ON chunks (record_id)",
    """
    CREATE TABLE embeddings (
        chunk_id        uuid NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
        embedding_model text NOT NULL,
        vector          halfvec(1024) NOT NULL,
        created_at      timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (chunk_id, embedding_model)
    )
    """,
    # One partial HNSW index per embedding model (cosine distance)
    """
    CREATE INDEX embeddings_bge_m3_hnsw ON embeddings
        USING hnsw (vector halfvec_cosine_ops)
        WITH (m = 16, ef_construction = 64)
        WHERE embedding_model = 'bge-m3'
    """,
)

_PIPELINE_CONFIGS = (
    """
    CREATE TABLE pipeline_configs (
        id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        name        text    NOT NULL,
        version     integer NOT NULL,
        settings    jsonb   NOT NULL,
        file_path   text    NOT NULL,
        file_sha256 char(64) NOT NULL,
        is_active   boolean NOT NULL DEFAULT false,
        loaded_at   timestamptz NOT NULL DEFAULT now(),
        CONSTRAINT uq_config UNIQUE (name, version)
    )
    """,
    # FR-ADM-04: at most one active config
    "CREATE UNIQUE INDEX one_active_config ON pipeline_configs ((true)) WHERE is_active",
)

_CONVERSATIONS = (
    """
    CREATE TABLE conversations (
        id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        session_id text NOT NULL,
        title      text NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now(),
        updated_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX conversations_session ON conversations (session_id, updated_at DESC)",
    """
    CREATE TABLE messages (
        id                 uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        conversation_id    uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role               message_role NOT NULL,
        text               text NOT NULL,
        language           char(2),
        rewritten_question text,
        filters            jsonb NOT NULL DEFAULT '{}',
        citations          jsonb NOT NULL DEFAULT '[]',
        answer_type        answer_type,
        flags              text[] NOT NULL DEFAULT '{}',
        config_id          uuid REFERENCES pipeline_configs(id),
        trace_id           text,
        created_at         timestamptz NOT NULL DEFAULT now(),
        CONSTRAINT assistant_has_type CHECK (role = 'user' OR answer_type IS NOT NULL),
        CONSTRAINT no_citations_unless_answer CHECK (
            answer_type IS DISTINCT FROM 'refusal' AND answer_type IS DISTINCT FROM 'small_talk'
            OR citations = '[]'::jsonb
        )
    )
    """,
    "CREATE INDEX messages_conversation ON messages (conversation_id, created_at)",
    """
    CREATE TABLE feedback (
        id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        message_id     uuid UNIQUE REFERENCES messages(id) ON DELETE SET NULL,
        rating         rating_value NOT NULL,
        reasons        text[] NOT NULL DEFAULT '{}',
        comment        text CHECK (char_length(comment) <= 500),
        config_id      uuid REFERENCES pipeline_configs(id),
        trace_id       text,
        question_text  text,
        created_at     timestamptz NOT NULL DEFAULT now(),
        updated_at     timestamptz NOT NULL DEFAULT now()
    )
    """,
)

_EVALUATION = (
    """
    CREATE TABLE eval_runs (
        id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        config_id        uuid NOT NULL REFERENCES pipeline_configs(id),
        test_set_version text NOT NULL,
        prompt_versions  jsonb NOT NULL,
        model_names      jsonb NOT NULL,
        git_commit       text,
        status           eval_status NOT NULL DEFAULT 'running',
        started_at       timestamptz NOT NULL DEFAULT now(),
        duration_s       real,
        cost_estimate_eur numeric(8,4),
        cost_eur         numeric(8,4),
        metrics          jsonb,
        error            text
    )
    """,
    """
    CREATE TABLE eval_results (
        eval_run_id   uuid NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
        question_id   text NOT NULL,
        retrieved_ids text[] NOT NULL DEFAULT '{}',
        answer        text,
        answer_type   answer_type,
        citations     jsonb NOT NULL DEFAULT '[]',
        scores        jsonb NOT NULL DEFAULT '{}',
        latency_ms    integer,
        input_tokens  integer,
        output_tokens integer,
        error         text,
        PRIMARY KEY (eval_run_id, question_id)
    )
    """,
    # "immutable" = referenced by any eval_runs row (no stored flag)
    """
    CREATE VIEW config_usage AS
        SELECT c.id, c.name, c.version, count(e.id) AS eval_runs, (count(e.id) > 0) AS immutable
        FROM pipeline_configs c LEFT JOIN eval_runs e ON e.config_id = c.id
        GROUP BY c.id
    """,
)

_PLATFORM = (
    """
    CREATE TABLE rate_limit_buckets (
        key          text NOT NULL,
        window_start timestamptz NOT NULL,
        count        integer NOT NULL DEFAULT 0,
        PRIMARY KEY (key, window_start)
    )
    """,
    """
    CREATE TABLE login_attempts (
        ip_hash      char(64) NOT NULL,
        attempted_at timestamptz NOT NULL DEFAULT now(),
        success      boolean NOT NULL
    )
    """,
    "CREATE INDEX login_attempts_ip ON login_attempts (ip_hash, attempted_at DESC)",
    """
    CREATE TABLE llm_costs_daily (
        day      date PRIMARY KEY,
        cost_eur numeric(10,4) NOT NULL DEFAULT 0,
        calls    integer NOT NULL DEFAULT 0
    )
    """,
)

# ---------------------------------------------------------------------------------------------
# Roles and grants (db-schema.md section 5, NFR-SEC-03)
# ---------------------------------------------------------------------------------------------

_INGEST_GRANTS = (
    f"GRANT USAGE ON SCHEMA public TO {INGEST_ROLE}",
    # SELECT is included because upserts and change detection must read what they write.
    f"""GRANT SELECT, INSERT, UPDATE, DELETE ON
        records, record_vehicles, record_components, chunks, embeddings,
        ingestion_runs, raw_files, rejected_rows
        TO {INGEST_ROLE}""",
    f"GRANT SELECT ON pipeline_configs TO {INGEST_ROLE}",
)

_API_GRANTS = (
    f"GRANT USAGE ON SCHEMA public TO {API_ROLE}",
    # Read-only on the source data: a prompt injection or API bug cannot alter records, chunks or embeddings.
    f"""GRANT SELECT ON
        records, record_vehicles, record_components, chunks, embeddings, ingestion_runs
        TO {API_ROLE}""",
    # Start a run (insert) and cancel it (status only, column-level).
    f"GRANT INSERT ON ingestion_runs TO {API_ROLE}",
    f"GRANT UPDATE (status) ON ingestion_runs TO {API_ROLE}",
    f"""GRANT SELECT, INSERT, UPDATE, DELETE ON
        conversations, messages, feedback, eval_runs, eval_results,
        rate_limit_buckets, login_attempts, llm_costs_daily
        TO {API_ROLE}""",
    # The config loader inserts configs; the admin page switches the active one.
    f"GRANT SELECT, INSERT ON pipeline_configs TO {API_ROLE}",
    f"GRANT UPDATE (is_active) ON pipeline_configs TO {API_ROLE}",
)

_DROP_OBJECTS = (
    "DROP VIEW IF EXISTS config_usage",
    "DROP TABLE IF EXISTS llm_costs_daily",
    "DROP TABLE IF EXISTS login_attempts",
    "DROP TABLE IF EXISTS rate_limit_buckets",
    "DROP TABLE IF EXISTS eval_results",
    "DROP TABLE IF EXISTS eval_runs",
    "DROP TABLE IF EXISTS feedback",
    "DROP TABLE IF EXISTS messages",
    "DROP TABLE IF EXISTS conversations",
    "DROP TABLE IF EXISTS pipeline_configs",
    "DROP TABLE IF EXISTS embeddings",
    "DROP TABLE IF EXISTS chunks",
    "DROP TABLE IF EXISTS record_components",
    "DROP TABLE IF EXISTS record_vehicles",
    "DROP TABLE IF EXISTS records",
    "DROP TABLE IF EXISTS rejected_rows",
    "DROP TABLE IF EXISTS raw_files",
    "DROP TABLE IF EXISTS ingestion_runs",
    "DROP TYPE IF EXISTS eval_status",
    "DROP TYPE IF EXISTS rating_value",
    "DROP TYPE IF EXISTS answer_type",
    "DROP TYPE IF EXISTS message_role",
    "DROP TYPE IF EXISTS run_status",
    "DROP TYPE IF EXISTS record_type",
)


def _create_role(role: str, password_env: str) -> None:
    """Create the login role if missing and set its password without sending it in clear text.

    libpq turns the password into a SCRAM-SHA-256 verifier on the client, so neither the password nor a
    statement containing it can appear in server logs, error messages or Alembic output.
    """
    password = os.environ.get(password_env)
    if not password:
        raise RuntimeError(
            f"Environment variable {password_env} is required to create the database role {role} "
            "but is not set."
        )

    raw = op.get_bind().connection.driver_connection
    if raw is None:  # pragma: no cover - a driver connection always exists inside a migration
        raise RuntimeError("No driver connection available to set the role password.")

    # CREATE ROLE has no IF NOT EXISTS, so guard with pg_roles (idempotent).
    _execute(
        sql.SQL(
            """
            DO $do$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = {name}) THEN
                    CREATE ROLE {role} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
                END IF;
            END
            $do$
            """
        )
        .format(name=sql.Literal(role), role=sql.Identifier(role))
        .as_string(raw)
    )
    verifier = raw.pgconn.encrypt_password(password.encode(), role.encode(), b"scram-sha-256").decode()
    _execute(
        sql.SQL(
            "ALTER ROLE {role} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION "
            "PASSWORD {verifier}"
        )
        .format(role=sql.Identifier(role), verifier=sql.Literal(verifier))
        .as_string(raw)
    )


def _revoke_role(role: str) -> None:
    """Remove every privilege the role holds in this database (guarded: the role may not exist)."""
    raw = op.get_bind().connection.driver_connection
    _execute(
        sql.SQL(
            """
            DO $do$
            BEGIN
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = {name}) THEN
                    DROP OWNED BY {role};
                END IF;
            END
            $do$
            """
        )
        .format(name=sql.Literal(role), role=sql.Identifier(role))
        .as_string(raw)
    )


def upgrade() -> None:
    for group in (
        _EXTENSIONS_AND_TYPES,
        _INGESTION_BOOKKEEPING,
        _SOURCE_RECORDS,
        _CHUNKS_AND_EMBEDDINGS,
        _PIPELINE_CONFIGS,
        _CONVERSATIONS,
        _EVALUATION,
        _PLATFORM,
    ):
        for statement in group:
            _execute(statement)

    _create_role(INGEST_ROLE, "ALETHEIA_INGEST_DB_PASSWORD")
    _create_role(API_ROLE, "ALETHEIA_API_DB_PASSWORD")
    for statement in (*_INGEST_GRANTS, *_API_GRANTS):
        _execute(statement)


def downgrade() -> None:
    roles = (INGEST_ROLE, API_ROLE)
    for role in roles:
        _revoke_role(role)
    for statement in _DROP_OBJECTS:
        _execute(statement)
    for role in roles:
        _execute(f"DROP ROLE IF EXISTS {role}")
    _execute("DROP EXTENSION IF EXISTS vector")
