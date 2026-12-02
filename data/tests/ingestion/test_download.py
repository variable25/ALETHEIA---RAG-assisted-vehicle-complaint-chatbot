"""Unit tests for FR-ING-01 (download source data). No network: httpx.MockTransport + tmp_path."""

import hashlib
import uuid
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from aletheia_data.ingestion import download as download_module
from aletheia_data.ingestion import rawstore as rawstore_module
from aletheia_data.ingestion.download import (
    RETRY_DELAYS_SECONDS,
    DownloadedFile,
    DownloadError,
    download_file,
    fetch_sources,
)
from aletheia_data.ingestion.sources import DEFAULT_SOURCE_URLS, SourcesConfig, file_name_from_url

RECALL_URL = "https://files.example.test/rcl/FLAT_RCL_POST_2010.zip"
COMPLAINT_URL = "https://files.example.test/cmpl/COMPLAINTS_RECEIVED_2020-2024.zip"
FIXED_TIME = datetime(2026, 12, 2, 8, 30, tzinfo=UTC)

Handler = Callable[[httpx.Request], httpx.Response]


def unread(response: httpx.Response) -> httpx.Response:
    """Re-wrap a pre-read mock response as a fresh stream, so the code under test sees wire bytes."""
    if not isinstance(response.stream, httpx.ByteStream):
        return response
    raw = b"".join(response.stream)  # type: ignore[arg-type]
    return httpx.Response(response.status_code, headers=response.headers, stream=httpx.ByteStream(raw))


def _client(handler: Handler) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(lambda request: unread(handler(request))), follow_redirects=True
    )


def _serving(content_by_url: dict[str, bytes]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        content = content_by_url.get(str(request.url))
        if content is None:
            return httpx.Response(404)
        return httpx.Response(200, content=content)

    return handler


class Sleeps:
    """Stands in for time.sleep and remembers what was asked for."""

    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


class FakeStore:
    """In-memory stand-in for RawFileStore: a recorded file becomes the new 'last successful' checksum."""

    def __init__(self) -> None:
        self.checksums: dict[str, str] = {}
        self.recorded: list[tuple[str, DownloadedFile]] = []

    def last_checksum(self, source_url: str) -> str | None:
        return self.checksums.get(source_url)

    def record_many(self, run_id: uuid.UUID | str, files: Sequence[DownloadedFile]) -> None:
        for file in files:
            self.recorded.append((str(run_id), file))
            self.checksums[file.source_url] = file.sha256


def _config(raw_dir: Path, *urls: str) -> SourcesConfig:
    return SourcesConfig(source_urls=urls, raw_dir=raw_dir)


def _files_in(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


# --------------------------------------------------------------------------------------------
# Acceptance criterion 1: raw file saved with URL, timestamp and checksum
# --------------------------------------------------------------------------------------------


def test_FR_ING_01_raw_file_saved_with_url_timestamp_checksum(tmp_path: Path) -> None:
    content = b"PK\x03\x04 fake zip bytes \xff\x00\xfe"
    sleeps = Sleeps()

    result = download_file(
        RECALL_URL, tmp_path, _client(_serving({RECALL_URL: content})), sleep=sleeps, now=lambda: FIXED_TIME
    )

    digest = hashlib.sha256(content).hexdigest()
    assert result.source_url == RECALL_URL
    assert result.sha256 == digest
    assert result.size_bytes == len(content)
    assert result.downloaded_at == FIXED_TIME
    assert result.local_path == tmp_path / f"{digest[:12]}_FLAT_RCL_POST_2010.zip"
    assert result.local_path.read_bytes() == content  # stored unchanged
    assert _files_in(tmp_path) == [result.local_path.name]  # no temp file left behind
    assert sleeps.calls == []  # a successful first attempt never waits


def test_FR_ING_01_file_is_stored_unchanged_even_when_server_offers_compression(tmp_path: Path) -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("accept-encoding"))
        return httpx.Response(200, content=b"zip-bytes")

    result = download_file(RECALL_URL, tmp_path, _client(handler))

    assert seen == ["identity"]
    assert result.local_path.read_bytes() == b"zip-bytes"


def test_FR_ING_01_gzip_encoded_response_is_stored_as_sent_not_decoded(tmp_path: Path) -> None:
    import gzip

    wire = gzip.compress(b"PK-pretend-zip-bytes" * 50)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=wire, headers={"content-encoding": "gzip", "content-length": str(len(wire))}
        )

    result = download_file(RECALL_URL, tmp_path, _client(handler))

    assert result.local_path.read_bytes() == wire
    assert result.size_bytes == len(wire)
    assert result.sha256 == hashlib.sha256(wire).hexdigest()


def test_FR_ING_01_destination_directory_is_created(tmp_path: Path) -> None:
    target = tmp_path / "data" / "raw"

    result = download_file(RECALL_URL, target, _client(_serving({RECALL_URL: b"x"})))

    assert result.local_path.parent == target
    assert result.local_path.is_file()


def test_FR_ING_01_same_bytes_downloaded_twice_keep_a_single_file(tmp_path: Path) -> None:
    client = _client(_serving({RECALL_URL: b"same bytes"}))

    first = download_file(RECALL_URL, tmp_path, client)
    second = download_file(RECALL_URL, tmp_path, client)

    assert first.local_path == second.local_path
    assert not first.already_stored
    assert second.already_stored
    assert _files_in(tmp_path) == [first.local_path.name]


def test_FR_ING_01_changed_file_is_stored_next_to_the_old_version(tmp_path: Path) -> None:
    old = download_file(RECALL_URL, tmp_path, _client(_serving({RECALL_URL: b"version 1"})))
    new = download_file(RECALL_URL, tmp_path, _client(_serving({RECALL_URL: b"version 2"})))

    assert old.local_path != new.local_path
    assert old.local_path.read_bytes() == b"version 1"  # earlier raw file stays reproducible
    assert new.local_path.read_bytes() == b"version 2"


# --------------------------------------------------------------------------------------------
# Acceptance criterion 3: retries, backoff, clear error, nothing left behind
# --------------------------------------------------------------------------------------------


def test_FR_ING_01_retries_three_times_with_backoff_2_8_30(tmp_path: Path) -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(503)

    sleeps = Sleeps()

    with pytest.raises(DownloadError) as info:
        download_file(RECALL_URL, tmp_path, _client(handler), sleep=sleeps)

    assert RETRY_DELAYS_SECONDS == (2.0, 8.0, 30.0)
    assert sleeps.calls == [2.0, 8.0, 30.0]
    assert len(requests) == 4  # first attempt + 3 retries
    error = info.value
    assert error.url == RECALL_URL
    assert error.attempts == 4
    assert error.last_status == 503
    message = str(error)
    assert RECALL_URL in message and "4 attempt" in message and "503" in message


def test_FR_ING_01_succeeds_when_a_retry_works(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500) if calls["n"] < 3 else httpx.Response(200, content=b"finally")

    sleeps = Sleeps()

    result = download_file(RECALL_URL, tmp_path, _client(handler), sleep=sleeps)

    assert calls["n"] == 3
    assert sleeps.calls == [2.0, 8.0]
    assert result.local_path.read_bytes() == b"finally"
    assert _files_in(tmp_path) == [result.local_path.name]


def test_FR_ING_01_network_error_is_retried_and_named_in_the_error(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("name resolution failed", request=request)

    sleeps = Sleeps()

    with pytest.raises(DownloadError) as info:
        download_file(RECALL_URL, tmp_path, _client(handler), sleep=sleeps)

    assert sleeps.calls == [2.0, 8.0, 30.0]
    assert info.value.last_status is None
    assert "ConnectError" in str(info.value) and "name resolution failed" in str(info.value)


@pytest.mark.parametrize("status", [204, 206, 403, 404, 500, 502, 503])
def test_FR_ING_01_non_200_status_is_a_failure(tmp_path: Path, status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=b"" if status == 204 else b"body that must not be stored")

    sleeps = Sleeps()

    with pytest.raises(DownloadError) as info:
        download_file(RECALL_URL, tmp_path, _client(handler), sleep=sleeps)

    assert info.value.last_status == status
    assert len(sleeps.calls) == 3
    assert _files_in(tmp_path) == []


def test_FR_ING_01_failure_leaves_no_partial_file(tmp_path: Path) -> None:
    def broken_body() -> Iterator[bytes]:
        yield b"first half of the file"
        raise httpx.ReadError("connection reset")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=broken_body())

    with pytest.raises(DownloadError, match="ReadError"):
        download_file(RECALL_URL, tmp_path, _client(handler), sleep=Sleeps())

    assert _files_in(tmp_path) == []


def test_FR_ING_01_truncated_body_is_a_failure(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"short", headers={"content-length": "500"})

    with pytest.raises(DownloadError, match="incomplete body"):
        download_file(RECALL_URL, tmp_path, _client(handler), sleep=Sleeps())

    assert _files_in(tmp_path) == []


def test_FR_ING_01_failure_leaves_existing_raw_files_untouched(tmp_path: Path) -> None:
    good = download_file(RECALL_URL, tmp_path, _client(_serving({RECALL_URL: b"good old file"})))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    with pytest.raises(DownloadError):
        download_file(RECALL_URL, tmp_path, _client(lambda request: httpx.Response(500)), sleep=Sleeps())

    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert good.local_path.read_bytes() == b"good old file"


# --------------------------------------------------------------------------------------------
# Acceptance criterion 2: unchanged checksum => "no change"
# --------------------------------------------------------------------------------------------


def test_FR_ING_01_unchanged_checksum_reports_no_change(tmp_path: Path) -> None:
    contents = {RECALL_URL: b"recalls v1", COMPLAINT_URL: b"complaints v1"}
    config = _config(tmp_path, RECALL_URL, COMPLAINT_URL)
    store = FakeStore()
    client = _client(_serving(contents))

    first = fetch_sources(config, store, uuid.uuid4(), client)
    assert not first.no_change
    assert [f.status for f in first.files] == ["changed", "changed"]
    assert all(f.previous_sha256 is None for f in first.files)
    files_after_first = _files_in(tmp_path)

    second = fetch_sources(config, store, uuid.uuid4(), client)

    assert second.no_change
    assert [f.status for f in second.files] == ["unchanged", "unchanged"]
    assert second.changed == ()
    assert _files_in(tmp_path) == files_after_first  # no redundant second copy


def test_FR_ING_01_one_changed_file_means_the_run_is_not_no_change(tmp_path: Path) -> None:
    config = _config(tmp_path, RECALL_URL, COMPLAINT_URL)
    store = FakeStore()
    fetch_sources(config, store, uuid.uuid4(), _client(_serving({RECALL_URL: b"r1", COMPLAINT_URL: b"c1"})))

    result = fetch_sources(
        config, store, uuid.uuid4(), _client(_serving({RECALL_URL: b"r1", COMPLAINT_URL: b"c2"}))
    )

    assert not result.no_change
    assert {f.file.source_url: f.status for f in result.files} == {
        RECALL_URL: "unchanged",
        COMPLAINT_URL: "changed",
    }
    changed = result.changed[0]
    assert changed.previous_sha256 == hashlib.sha256(b"c1").hexdigest()


def test_FR_ING_01_all_downloads_are_recorded_for_the_run(tmp_path: Path) -> None:
    run_id = uuid.uuid4()
    config = _config(tmp_path, RECALL_URL, COMPLAINT_URL)
    store = FakeStore()

    result = fetch_sources(
        config,
        store,
        run_id,
        _client(_serving({RECALL_URL: b"r", COMPLAINT_URL: b"c"})),
        now=lambda: FIXED_TIME,
    )

    assert [(rid, f.source_url) for rid, f in store.recorded] == [
        (str(run_id), RECALL_URL),
        (str(run_id), COMPLAINT_URL),
    ]
    assert [f.file for f in result.files] == [f for _, f in store.recorded]
    assert all(f.downloaded_at == FIXED_TIME for _, f in store.recorded)


def test_FR_ING_01_failed_file_stops_the_job_and_changes_nothing(tmp_path: Path) -> None:
    keep = download_file(RECALL_URL, tmp_path, _client(_serving({RECALL_URL: b"r-old"})))
    before = _files_in(tmp_path)
    store = FakeStore()
    store.checksums[RECALL_URL] = keep.sha256
    config = _config(tmp_path, RECALL_URL, COMPLAINT_URL)
    # The recall file changed upstream (new file on disk), the complaint file is unreachable.
    handler = _serving({RECALL_URL: b"r-new"})

    def failing_second(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503) if str(request.url) == COMPLAINT_URL else handler(request)

    with pytest.raises(DownloadError) as info:
        fetch_sources(config, store, uuid.uuid4(), _client(failing_second), sleep=Sleeps())

    assert info.value.url == COMPLAINT_URL
    assert store.recorded == []  # nothing written to the database
    assert store.checksums == {RECALL_URL: keep.sha256}
    assert _files_in(tmp_path) == before  # the new recall file of this attempt was cleaned up
    assert keep.local_path.read_bytes() == b"r-old"


def test_FR_ING_01_database_failure_removes_files_created_by_the_fetch(tmp_path: Path) -> None:
    class BrokenStore(FakeStore):
        def record_many(self, run_id: uuid.UUID | str, files: Sequence[DownloadedFile]) -> None:
            raise RuntimeError("database unavailable")

    config = _config(tmp_path, RECALL_URL)

    with pytest.raises(RuntimeError, match="database unavailable"):
        fetch_sources(config, BrokenStore(), uuid.uuid4(), _client(_serving({RECALL_URL: b"r"})))

    assert _files_in(tmp_path) == []


# --------------------------------------------------------------------------------------------
# URLs come from configuration, not from code
# --------------------------------------------------------------------------------------------


def test_FR_ING_01_urls_come_from_config_not_code(tmp_path: Path) -> None:
    other = "https://mirror.example.test/other/ONLY_THIS.zip"
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=b"zip")

    fetch_sources(_config(tmp_path, other), FakeStore(), uuid.uuid4(), _client(handler))

    assert requested == [other]
    # No source URL is hard-coded in the download logic or in the database access.
    for module in (download_module, rawstore_module):
        assert module.__file__ is not None
        assert "nhtsa" not in Path(module.__file__).read_text(encoding="utf-8").lower()


def test_FR_ING_01_default_config_lists_the_four_nhtsa_files() -> None:
    config = SourcesConfig()

    assert config.source_urls == (
        "https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip",
        "https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2015-2019.zip",
        "https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2020-2024.zip",
        "https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2025-2026.zip",
    )
    assert config.source_urls == DEFAULT_SOURCE_URLS
    assert config.raw_dir == Path("data/raw")


def test_FR_ING_01_urls_can_be_overridden_from_environment_as_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALETHEIA_SOURCE_URLS", f'["{RECALL_URL}", "{COMPLAINT_URL}"]')

    assert SourcesConfig().source_urls == (RECALL_URL, COMPLAINT_URL)


def test_FR_ING_01_urls_can_be_overridden_from_environment_as_comma_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALETHEIA_SOURCE_URLS", f" {RECALL_URL} , {COMPLAINT_URL},")

    assert SourcesConfig().source_urls == (RECALL_URL, COMPLAINT_URL)


def test_FR_ING_01_raw_dir_can_be_overridden_from_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ALETHEIA_RAW_DIR", str(tmp_path / "elsewhere"))

    assert SourcesConfig().raw_dir == tmp_path / "elsewhere"


@pytest.mark.parametrize(
    "bad",
    [
        "ftp://files.example.test/a.zip",
        "not a url",
        "",
        "https://a.example.test/x.zip,https://a.example.test/x.zip",
        "[1, 2]",
        "[broken json",
    ],
)
def test_FR_ING_01_invalid_url_configuration_is_rejected(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("ALETHEIA_SOURCE_URLS", bad)

    with pytest.raises(ValueError):
        SourcesConfig()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://x.test/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip", "FLAT_RCL_POST_2010.zip"),
        ("https://x.test/a/b/COMPLAINTS_RECEIVED_2020-2024.zip?x=1", "COMPLAINTS_RECEIVED_2020-2024.zip"),
        ("https://x.test/a/..%2F..%2Fevil.zip", "evil.zip"),
        ("https://x.test/", "download"),
    ],
)
def test_FR_ING_01_file_name_is_safe(url: str, expected: str) -> None:
    assert file_name_from_url(url) == expected
