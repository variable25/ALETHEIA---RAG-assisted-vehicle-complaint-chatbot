"""Database tests for the raw-file store (FR-ING-01, db-schema.md section 3: `raw_files`).

They need PostgreSQL with migrations already at head (this module never runs migrations). The POSTGRES_*
variables come from the environment, or from the `.env` file in the repository root for any variable that
is not set. Every test works inside a transaction that is rolled back, so the database is left unchanged.
The module is skipped with a reason when the database is not reachable or the schema is missing.
"""

import os
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from aletheia_data.ingestion.download import DownloadedFile, fetch_sources
from aletheia_data.ingestion.rawstore import RawFileStore, engine_from_env
from aletheia_data.ingestion.sources import SourcesConfig
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import DBAPIError, SQLAlchemyError


def unread(response: httpx.Response) -> httpx.Response:
    """Re-wrap a pre-read mock response as a fresh stream, so the code under test sees wire bytes."""
    if not isinstance(response.stream, httpx.ByteStream):
        return response
    raw = b"".join(response.stream)  # type: ignore[arg-type]
    return httpx.Response(response.status_code, headers=response.headers, stream=httpx.ByteStream(raw))


pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
URL_A = "https://files.example.test/rcl/FLAT_RCL_POST_2010.zip"
URL_B = "https://files.example.test/cmpl/COMPLAINTS_RECEIVED_2020-2024.zip"
T0 = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)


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


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    with pytest.MonkeyPatch.context() as patch:
        for key, value in _read_dotenv(REPO_ROOT / ".env").items():
            if key not in os.environ:
                patch.setenv(key, value)
        missing = [n for n in ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD") if not os.environ.get(n)]
        if missing:
            pytest.skip(f"database environment not configured: {', '.join(missing)}")
        engine = engine_from_env()
        try:
            with engine.connect() as probe:
                present = probe.execute(
                    text(
                        "SELECT to_regclass('public.raw_files') IS NOT NULL AND "
                        "to_regclass('public.ingestion_runs') IS NOT NULL"
                    )
                ).scalar_one()
        except (DBAPIError, SQLAlchemyError) as exc:
            engine.dispose()
            pytest.skip(f"PostgreSQL not reachable: {exc}")
        if not present:
            engine.dispose()
            pytest.skip("schema not found: run `alembic upgrade head` first (these tests never migrate)")
        yield engine
        engine.dispose()


@pytest.fixture
def conn(engine: Engine) -> Iterator[Connection]:
    """A connection in a transaction that is always rolled back."""
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            yield connection
        finally:
            transaction.rollback()


@pytest.fixture
def store(conn: Connection) -> RawFileStore:
    return RawFileStore(conn)


def _insert_run(conn: Connection, status: str) -> uuid.UUID:
    if status == "running":
        active = conn.execute(
            text("SELECT count(*) FROM ingestion_runs WHERE status = 'running'")
        ).scalar_one()
        if active:
            pytest.skip("a real ingestion run is active")
    run_id = conn.execute(
        text(
            "INSERT INTO ingestion_runs (scope, status, finished_at) "
            "VALUES ('{}', CAST(:status AS run_status), :finished_at) RETURNING id"
        ),
        {"status": status, "finished_at": None if status == "running" else T0},
    ).scalar_one()
    assert isinstance(run_id, uuid.UUID)
    return run_id


def _file(url: str, sha_char: str, at: datetime, path: str | None = None, size: int = 10) -> DownloadedFile:
    return DownloadedFile(
        source_url=url,
        local_path=Path(path or f"data/raw/{sha_char * 12}_{url.rsplit('/', 1)[-1]}"),
        sha256=sha_char * 64,
        size_bytes=size,
        downloaded_at=at,
    )


def test_FR_ING_01_record_stores_url_path_checksum_size_and_timestamp(conn: Connection) -> None:
    store = RawFileStore(conn)
    run_id = _insert_run(conn, "success")
    file = _file(URL_A, "a", T0, size=123456789)

    store.record(run_id, file)

    row = conn.execute(
        text(
            "SELECT run_id, source_url, local_path, sha256, size_bytes, downloaded_at "
            "FROM raw_files WHERE run_id = :run_id"
        ),
        {"run_id": run_id},
    ).one()
    assert row.run_id == run_id
    assert row.source_url == URL_A
    assert row.local_path == file.local_path.as_posix()
    assert row.sha256 == "a" * 64
    assert row.size_bytes == 123456789
    assert row.downloaded_at == T0


def test_FR_ING_01_record_accepts_run_id_as_string(conn: Connection, store: RawFileStore) -> None:
    run_id = _insert_run(conn, "success")

    store.record(str(run_id), _file(URL_A, "a", T0))

    assert store.last_checksum(URL_A) == "a" * 64


def test_FR_ING_01_no_history_means_no_checksum(store: RawFileStore) -> None:
    assert store.last_checksum("https://files.example.test/never-downloaded.zip") is None
    assert store.last_success("https://files.example.test/never-downloaded.zip") is None


def test_FR_ING_01_last_checksum_is_the_newest_successful_download(
    conn: Connection, store: RawFileStore
) -> None:
    older = _insert_run(conn, "success")
    newer = _insert_run(conn, "success")
    store.record(older, _file(URL_A, "a", T0))
    store.record(newer, _file(URL_A, "b", T0 + timedelta(days=7)))
    store.record(newer, _file(URL_B, "c", T0 + timedelta(days=7)))

    assert store.last_checksum(URL_A) == "b" * 64
    assert store.last_checksum(URL_B) == "c" * 64  # other URLs do not leak into each other
    found = store.last_success(URL_A)
    assert found is not None
    assert found.run_id == newer
    assert found.local_path == _file(URL_A, "b", T0).local_path.as_posix()
    assert found.downloaded_at == T0 + timedelta(days=7)


@pytest.mark.parametrize("status", ["failed", "cancelled", "partial", "running"])
def test_FR_ING_01_runs_that_did_not_finish_successfully_never_count(
    conn: Connection, store: RawFileStore, status: str
) -> None:
    good = _insert_run(conn, "success")
    store.record(good, _file(URL_A, "a", T0))
    other = _insert_run(conn, status)
    store.record(other, _file(URL_A, "f", T0 + timedelta(days=1)))

    assert store.last_checksum(URL_A) == "a" * 64


def test_FR_ING_01_no_change_run_counts_as_successful(conn: Connection, store: RawFileStore) -> None:
    store.record(_insert_run(conn, "success"), _file(URL_A, "a", T0))
    store.record(_insert_run(conn, "no_change"), _file(URL_A, "a", T0 + timedelta(days=1)))

    found = store.last_success(URL_A)
    assert found is not None and found.sha256 == "a" * 64
    assert found.downloaded_at == T0 + timedelta(days=1)


def test_FR_ING_01_counted_statuses_can_be_changed(conn: Connection) -> None:
    run_id = _insert_run(conn, "partial")
    RawFileStore(conn).record(run_id, _file(URL_A, "p", T0))

    assert RawFileStore(conn).last_checksum(URL_A) is None
    assert RawFileStore(conn, counted_statuses=("partial",)).last_checksum(URL_A) == "p" * 64


def test_FR_ING_01_record_for_an_unknown_run_is_refused(conn: Connection, store: RawFileStore) -> None:
    with pytest.raises(DBAPIError), conn.begin_nested():
        store.record(uuid.uuid4(), _file(URL_A, "a", T0))  # foreign key to ingestion_runs

    assert store.last_checksum(URL_A) is None


def test_FR_ING_01_fetch_sources_reports_no_change_against_the_database(
    conn: Connection, store: RawFileStore, tmp_path: Path
) -> None:
    contents = {URL_A: b"recalls", URL_B: b"complaints"}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=contents[str(request.url)])

    client = httpx.Client(transport=httpx.MockTransport(lambda request: unread(handler(request))))
    config = SourcesConfig(source_urls=(URL_A, URL_B), raw_dir=tmp_path)

    first_run = _insert_run(conn, "running")
    first = fetch_sources(config, store, first_run, client)
    assert not first.no_change
    conn.execute(
        text("UPDATE ingestion_runs SET status = 'success', finished_at = now() WHERE id = :id"),
        {"id": first_run},
    )

    second_run = _insert_run(conn, "running")
    second = fetch_sources(config, store, second_run, client)

    assert second.no_change
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f.file.local_path.name for f in first.files)
    rows = conn.execute(
        text("SELECT count(*) FROM raw_files WHERE run_id = :id"), {"id": second_run}
    ).scalar_one()
    assert rows == 2  # the check itself is recorded for the report

    # The file changes upstream: the next run reports it as changed.
    contents[URL_B] = b"complaints, new rows"
    conn.execute(
        text("UPDATE ingestion_runs SET status = 'no_change', finished_at = now() WHERE id = :id"),
        {"id": second_run},
    )
    third = fetch_sources(config, store, _insert_run(conn, "running"), client)

    assert not third.no_change
    assert {f.file.source_url: f.status for f in third.files} == {URL_A: "unchanged", URL_B: "changed"}


def test_NFR_SEC_03_ingest_role_can_read_the_baseline(engine: Engine) -> None:
    """The production job connects as aletheia_ingest; the baseline query must work with its privileges."""
    if not os.environ.get("ALETHEIA_INGEST_DB_PASSWORD"):
        pytest.skip("ALETHEIA_INGEST_DB_PASSWORD is not set")
    ingest_engine = engine_from_env("ingest")
    try:
        assert RawFileStore(ingest_engine).last_checksum("https://files.example.test/unknown.zip") is None
    finally:
        ingest_engine.dispose()
