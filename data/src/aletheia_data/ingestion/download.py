"""Download one source file into the raw-data area (FR-ING-01).

Rules implemented here:

* The file is streamed to a temporary `.part` file, hashed (SHA-256) while it streams, and then renamed
  atomically. A failed attempt never leaves a partial file behind and never touches existing raw files.
* The stored file is byte-for-byte what the server sent. It is named `<sha256[:12]>_<basename>`, so the name
  is deterministic and depends on the content: downloading the same bytes twice produces one file, and a
  changed file never overwrites the previous version (older raw files stay available for reproducible
  re-processing).
* A network error or any HTTP status other than 200 is retried 3 times, after 2 s, 8 s and 30 s. After the
  last attempt a `DownloadError` names the URL, the number of attempts and the last status or exception.

`fetch_sources` downloads every configured file, compares each checksum with the last successful one and
reports "no change" when all of them are identical.
"""

import hashlib
import logging
import os
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import httpx

from aletheia_data.ingestion.sources import SourcesConfig, file_name_from_url

logger = logging.getLogger(__name__)

RETRY_DELAYS_SECONDS: tuple[float, ...] = (2.0, 8.0, 30.0)
"""Pause before retry 1, 2 and 3 (FR-ING-01). One first attempt plus three retries = four attempts."""

_CHUNK_SIZE = 1024 * 1024
_HASH_PREFIX_LENGTH = 12

Sleep = Callable[[float], None]
Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class DownloadedFile:
    """One raw file as stored on disk, with the facts FR-ING-01 requires to be recorded."""

    source_url: str
    local_path: Path
    sha256: str
    size_bytes: int
    downloaded_at: datetime
    already_stored: bool = False
    """True when a file with identical content was already in the raw directory (nothing new was written)."""


class DownloadError(Exception):
    """A source file could not be downloaded after all attempts."""

    def __init__(self, url: str, attempts: int, last_error: str, last_status: int | None = None) -> None:
        self.url = url
        self.attempts = attempts
        self.last_error = last_error
        self.last_status = last_status
        super().__init__(f"Download of {url} failed after {attempts} attempt(s): {last_error}")


class _AttemptFailed(Exception):
    """Internal: one attempt failed in a way that is worth retrying."""

    def __init__(self, message: str, status: int | None = None) -> None:
        self.status = status
        super().__init__(message)


def build_client() -> httpx.Client:
    """The default HTTP client: follows redirects, generous read timeout for the large files."""
    return httpx.Client(
        timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0),
        follow_redirects=True,
        headers={"User-Agent": "aletheia-ingest/0.1"},
    )


def _attempt(client: httpx.Client, url: str, dest_dir: Path, name: str, now: Clock) -> DownloadedFile:
    temp_path = dest_dir / f".{name}.{uuid.uuid4().hex}.part"
    digest = hashlib.sha256()
    size = 0
    try:
        try:
            # identity: the zip must be stored exactly as published, not as a compressed transfer.
            with client.stream("GET", url, headers={"Accept-Encoding": "identity"}) as response:
                if response.status_code != 200:
                    raise _AttemptFailed(f"HTTP status {response.status_code}", response.status_code)
                with temp_path.open("wb") as handle:
                    # iter_raw: the bytes exactly as sent, never decoded from a Content-Encoding.
                    for chunk in response.iter_raw(_CHUNK_SIZE):
                        digest.update(chunk)
                        handle.write(chunk)
                        size += len(chunk)
                    handle.flush()
                    os.fsync(handle.fileno())
                expected = response.headers.get("content-length")
                if expected is not None and expected.isdigit() and int(expected) != size:
                    raise _AttemptFailed(f"incomplete body: got {size} of {expected} bytes")
        except httpx.HTTPError as exc:
            raise _AttemptFailed(f"{type(exc).__name__}: {exc}") from exc

        sha256 = digest.hexdigest()
        final_path = dest_dir / f"{sha256[:_HASH_PREFIX_LENGTH]}_{name}"
        already_stored = final_path.is_file() and final_path.stat().st_size == size
        if already_stored:
            temp_path.unlink()  # identical content is already there: keep it, do not rewrite
        else:
            os.replace(temp_path, final_path)  # atomic on the same file system
        return DownloadedFile(
            source_url=url,
            local_path=final_path,
            sha256=sha256,
            size_bytes=size,
            downloaded_at=now(),
            already_stored=already_stored,
        )
    finally:
        temp_path.unlink(missing_ok=True)


def download_file(
    url: str,
    dest_dir: Path,
    client: httpx.Client | None = None,
    *,
    sleep: Sleep = time.sleep,
    retry_delays: tuple[float, ...] = RETRY_DELAYS_SECONDS,
    now: Clock = _utc_now,
) -> DownloadedFile:
    """Download `url` into `dest_dir` and return what was stored.

    `client` and `sleep` are injectable so tests need neither a network nor real waiting.
    Raises `DownloadError` when every attempt failed (or when the local disk cannot be written).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = file_name_from_url(url)
    own_client = client is None
    http = build_client() if client is None else client
    max_attempts = len(retry_delays) + 1
    try:
        for attempt in range(1, max_attempts + 1):
            try:
                result = _attempt(http, url, dest_dir, name, now)
            except _AttemptFailed as failure:
                logger.warning(
                    "download_attempt_failed",
                    extra={
                        "source_url": url,
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "status": failure.status,
                        "error": str(failure),
                    },
                )
                if attempt == max_attempts:
                    raise DownloadError(url, attempt, str(failure), failure.status) from failure
                sleep(retry_delays[attempt - 1])
            except (OSError, httpx.InvalidURL) as exc:
                # Not transient (disk full, bad URL): retrying would not help.
                raise DownloadError(url, attempt, f"{type(exc).__name__}: {exc}") from exc
            else:
                logger.info(
                    "download_finished",
                    extra={
                        "source_url": url,
                        "sha256": result.sha256,
                        "size_bytes": result.size_bytes,
                        "already_stored": result.already_stored,
                        "attempts": attempt,
                    },
                )
                return result
    finally:
        if own_client:
            http.close()
    raise AssertionError("unreachable")  # pragma: no cover


# --------------------------------------------------------------------------------------------
# All configured files
# --------------------------------------------------------------------------------------------

FileStatus = Literal["changed", "unchanged"]


class ChecksumStore(Protocol):
    """What `fetch_sources` needs from the database (implemented by `rawstore.RawFileStore`)."""

    def last_checksum(self, source_url: str) -> str | None: ...

    def record_many(self, run_id: uuid.UUID | str, files: Sequence[DownloadedFile]) -> None: ...


@dataclass(frozen=True, slots=True)
class FetchedFile:
    """One downloaded file and how it compares with the last successful download."""

    file: DownloadedFile
    status: FileStatus
    previous_sha256: str | None


@dataclass(frozen=True, slots=True)
class FetchResult:
    files: tuple[FetchedFile, ...]
    elapsed_seconds: float

    @property
    def no_change(self) -> bool:
        """True only when every file is identical to its last successful download (FR-ING-01)."""
        return bool(self.files) and all(f.status == "unchanged" for f in self.files)

    @property
    def changed(self) -> tuple[FetchedFile, ...]:
        return tuple(f for f in self.files if f.status == "changed")


def fetch_sources(
    config: SourcesConfig,
    store: ChecksumStore,
    run_id: uuid.UUID | str,
    client: httpx.Client | None = None,
    *,
    sleep: Sleep = time.sleep,
    retry_delays: tuple[float, ...] = RETRY_DELAYS_SECONDS,
    now: Clock = _utc_now,
) -> FetchResult:
    """Download every configured URL and compare each checksum with the last successful download.

    All files are downloaded first; only when every download succeeded are the `raw_files` rows for `run_id`
    written (in one transaction). If any file fails, `DownloadError` is raised, nothing is recorded, and the
    files newly created by this call are removed, so a failed fetch changes neither the database nor the raw
    directory. Records, chunks and embeddings are never touched here.
    """
    started = time.monotonic()
    own_client = client is None
    http = build_client() if client is None else client
    downloaded: list[DownloadedFile] = []
    fetched: list[FetchedFile] = []
    try:
        for url in config.source_urls:
            file = download_file(url, config.raw_dir, http, sleep=sleep, retry_delays=retry_delays, now=now)
            downloaded.append(file)
            previous = store.last_checksum(url)
            status: FileStatus = "unchanged" if previous == file.sha256 else "changed"
            fetched.append(FetchedFile(file=file, status=status, previous_sha256=previous))
        store.record_many(run_id, downloaded)
    except BaseException:
        for file in downloaded:
            if not file.already_stored:
                file.local_path.unlink(missing_ok=True)
        raise
    finally:
        if own_client:
            http.close()

    result = FetchResult(files=tuple(fetched), elapsed_seconds=time.monotonic() - started)
    logger.info(
        "fetch_finished",
        extra={
            "files": len(result.files),
            "changed": len(result.changed),
            "no_change": result.no_change,
            "elapsed_seconds": round(result.elapsed_seconds, 2),
        },
    )
    return result
