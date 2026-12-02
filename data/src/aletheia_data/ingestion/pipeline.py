"""The ingestion run: download, parse, build, upsert, embed, analyse (FR-ING-01..09, FR-ADM-02, NFR-PERF-05).

``run_pipeline`` is one ingestion run from the NHTSA files to a searchable database. Stages, each with its
state, progress and timing written live into ``ingestion_runs.stage_timings`` (see ``report.py`` for how the
admin page reads them):

1. ``download``: fetch the configured files; when every checksum equals the last successful download the run
   ends as ``no_change`` and nothing else happens (FR-ING-01). Pass ``files`` to use local files instead.
2. ``records``: for each file, parse (scope-filtered while reading), normalise, scrub, build records,
   chunk and upsert in batches (FR-ING-02 to FR-ING-06). Rejected rows are stored in ``rejected_rows``.
3. ``embed``: embed every chunk that has no vector yet (FR-ING-07).
4. ``analyze``: refresh planner statistics so the indexes are used (FR-ING-08).

The run row is created first and always closed:

* ``success``; ``partial`` when some chunks could not be embedded;
* ``failed`` with the error text;
* cancelled (FR-ADM-02, D-33): the API sets ``ingestion_runs.cancel_requested_at`` (``runs.request_cancel``);
  Ctrl+C and the ``cancel`` callback act the same way. The pipeline checks between batches (at most once a
  second), stops at the next check, keeps everything loaded so far and finishes the run itself: ``partial``
  when records were written, ``cancelled`` when not. Loaded records are complete and consistent (each batch is
  one transaction), and a later run continues where this one stopped because the upsert and the embedding
  stage skip finished work.

Only one run can be active (database constraint).

Files are recognised by name: ``FLAT_RCL*`` is the recall file, ``COMPLAINTS_RECEIVED*`` a complaint file.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import httpx
from sqlalchemy import Connection, Engine, text

from .build_records import Provenance, RecordBuilder
from .download import FetchResult, fetch_sources
from .embedding import Embedder, EmbeddingResult, EmbeddingStage, default_embedder, record_embedding_totals
from .indexes import analyze
from .normalise import Normaliser
from .parse_common import RejectedRow, SourceFileError
from .parse_complaints import parse_complaints
from .parse_recalls import parse_recalls
from .rawstore import RawFileStore
from .recordstore import RecordStore, UpsertCounts, record_run_totals
from .runs import cancel_requested, finish_run, start_run, transaction, update_stage
from .scope import DEFAULT_SCOPE, LoadScope, ScopeFilter
from .sources import SourcesConfig, file_name_from_url

logger = logging.getLogger(__name__)

CANCEL_CHECK_SECONDS = 1.0
PROGRESS_WRITE_SECONDS = 2.0

_INSERT_REJECTED = text(
    """
    INSERT INTO rejected_rows (run_id, file_name, row_number, field, reason)
    VALUES (:run_id, :file_name, :row_number, :field, :reason)
    ON CONFLICT DO NOTHING
    """
)


@dataclass(slots=True)
class PipelineResult:
    run_id: UUID
    status: str
    upsert: UpsertCounts = field(default_factory=UpsertCounts)
    embedding: EmbeddingResult | None = None
    fetch: FetchResult | None = None
    seconds: dict[str, float] = field(default_factory=lambda: {})
    rows_rejected: int = 0
    total_seconds: float = 0.0
    cancelled: bool = False


def file_kind(name: str) -> str:
    """``recall`` or ``complaint`` for a source file name (the hash prefix of stored files is ignored)."""
    upper = name.upper()
    if "FLAT_RCL" in upper:
        return "recall"
    if "COMPLAINTS_RECEIVED" in upper:
        return "complaint"
    raise SourceFileError(f"cannot tell what kind of file this is: {name}")


def _store_rejected(engine: Engine | Connection, run_id: UUID, rows: Sequence[RejectedRow]) -> None:
    if not rows:
        return
    params = [
        {
            "run_id": run_id,
            "file_name": r.file_name,
            "row_number": r.row_number,
            "field": r.field,
            "reason": r.reason,
        }
        for r in rows
    ]
    with transaction(engine) as connection:
        connection.execute(_INSERT_REJECTED, params)


class _Cancel:
    """Has this run been cancelled? Asks the database at most once per ``interval`` seconds; once true,
    it stays true."""

    def __init__(
        self,
        engine: Engine | Connection,
        run_id: UUID,
        callback: Callable[[], bool] | None,
        interval: float = CANCEL_CHECK_SECONDS,
    ) -> None:
        self._engine = engine
        self._run_id = run_id
        self._callback = callback
        self._interval = interval
        self._last = 0.0
        self.is_set = False

    def __call__(self, *, force: bool = False) -> bool:
        """True once cancelled. ``force`` skips the once-per-interval throttle (used at stage boundaries)."""
        if self.is_set:
            return True
        now = time.monotonic()
        if self._callback is not None and self._callback():
            self.is_set = True
        elif force or now - self._last >= self._interval:
            self._last = now
            if cancel_requested(self._engine, self._run_id):
                self.is_set = True
        return self.is_set


class _Progress:
    """Writes the progress of one stage to the run row, at most once per ``interval`` seconds."""

    def __init__(
        self, engine: Engine | Connection, run_id: UUID, stage: str, interval: float = PROGRESS_WRITE_SECONDS
    ) -> None:
        self._engine = engine
        self._run_id = run_id
        self._stage = stage
        self._interval = interval
        self._last = 0.0

    def update(self, progress: float, detail: str, *, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._last >= self._interval:
            self._last = now
            update_stage(
                self._engine, self._run_id, self._stage, state="running", progress=progress, detail=detail
            )


def _until_cancelled[T](items: Iterable[T], cancel: _Cancel) -> Iterator[T]:
    """Yield from ``items`` until the run is cancelled (the checks are throttled by ``cancel``)."""
    for item in items:
        if cancel():
            return
        yield item


def run_pipeline(
    engine: Engine | Connection,
    *,
    scope: LoadScope = DEFAULT_SCOPE,
    sources: SourcesConfig | None = None,
    files: Sequence[tuple[str, Path]] | None = None,
    embed: bool = True,
    embedder: Embedder | None = None,
    log: Callable[[str], None] | None = None,
    client: httpx.Client | None = None,
    cancel: Callable[[], bool] | None = None,
    force: bool = False,
) -> PipelineResult:
    """One ingestion run on an engine, or on an open connection (the caller owns the transaction, as the
    tests do). ``files`` is a list of ``(original name, local path)`` that skips the download. ``cancel`` is
    an extra cancel request (the database status is always checked as well). ``force`` loads even when every
    file is unchanged (for example after a change to the reference data)."""
    say = log or (lambda message: logger.info(message))
    run_id = start_run(engine, scope)
    result = PipelineResult(run_id=run_id, status="running")
    stop = _Cancel(engine, run_id, cancel)
    started = time.monotonic()
    stage_name = "download"
    try:
        # -- download -----------------------------------------------------------------------------
        stage_start = time.monotonic()
        update_stage(engine, run_id, "download", state="running", progress=0.0, detail="fetching files")
        named: list[tuple[str, Path]]
        if files is not None:
            named = list(files)
        else:
            result.fetch = fetch_sources(sources or SourcesConfig(), RawFileStore(engine), run_id, client)
            named = [(file_name_from_url(f.file.source_url), f.file.local_path) for f in result.fetch.files]
        _done(engine, run_id, result, "download", stage_start, say, f"{len(named)} files")
        if result.fetch is not None and result.fetch.no_change and not force:
            finish_run(engine, run_id, "no_change")
            result.status = "no_change"
            say("no change: every file is identical to the last successful download")
            return result

        # -- records ------------------------------------------------------------------------------
        stage_name = "records"
        stage_start = time.monotonic()
        progress = _Progress(engine, run_id, "records")
        progress.update(0.0, "starting", force=True)
        normaliser = Normaliser.from_reference()
        scope_filter = ScopeFilter(scope, aliases=normaliser.aliases)
        builder = RecordBuilder(normaliser, scope_filter)
        store = RecordStore(engine)
        skipped_rows = 0
        ordered = sorted(named, key=lambda item: file_kind(item[0]) != "recall")
        for index, (name, path) in enumerate(ordered):
            if stop():
                break
            kind = file_kind(name)
            provenance = Provenance(source_file=name, retrieved_at=datetime.now(UTC), run_id=run_id)
            file_started = time.monotonic()
            progress.update(index / len(ordered), f"{name}: reading", force=True)
            if kind == "recall":
                recall_stream = parse_recalls(path, file_name=name, row_filter=scope_filter.row_filter)
                counts = store.upsert(_until_cancelled(builder.recalls(recall_stream, provenance), stop))
                stats, rejected = recall_stream.stats, recall_stream.rejected
            else:
                complaint_stream = parse_complaints(path, file_name=name, row_filter=scope_filter.row_filter)
                counts = store.upsert(
                    _until_cancelled(builder.complaints(complaint_stream, provenance), stop)
                )
                stats, rejected = complaint_stream.stats, complaint_stream.rejected
            result.upsert.add(counts)
            skipped_rows += stats.rows_skipped_filter + stats.rows_skipped_product_type
            result.rows_rejected += stats.rows_rejected
            _store_rejected(engine, run_id, rejected)
            progress.update(
                (index + 1) / len(ordered),
                f"{name}: {counts.records} records stored, {result.upsert.records} in total",
                force=True,
            )
            say(
                f"{name}: {counts.inserted} new, {counts.updated} changed, {counts.unchanged} unchanged "
                f"records in {time.monotonic() - file_started:.0f} s"
            )
        record_run_totals(
            engine,
            run_id,
            upsert=result.upsert,
            records_out_of_scope=builder.stats.records_out_of_scope + skipped_rows,
            unmapped_components=builder.stats.unmapped_components,
            pii_replacements=builder.stats.pii_replacements,
            extra_counts={
                "records_rejected": result.rows_rejected + builder.stats.records_invalid,
                "records_built": builder.stats.records_built,
            },
        )
        if stop(force=True):
            return _cancelled(engine, run_id, result, "records", stage_start, say)
        _done(engine, run_id, result, "records", stage_start, say, f"{result.upsert.records} records")

        # -- embeddings ---------------------------------------------------------------------------
        status = "success"
        if embed:
            stage_name = "embed"
            stage_start = time.monotonic()
            used = embedder or default_embedder()
            stage = EmbeddingStage(engine, used)
            pending = stage.pending()
            say(f"embedding {pending} chunks with {used.model_id}")
            embed_progress = _Progress(engine, run_id, "embed")
            embed_progress.update(0.0, f"0 of {pending} chunks", force=True)

            def on_batch(r: EmbeddingResult) -> None:
                done = r.embedded + r.failed
                embed_progress.update(done / pending if pending else 1.0, f"{done} of {pending} chunks")
                if r.batches % 50 == 0:
                    say(f"embedded {r.embedded} chunks")

            result.embedding = stage.run(should_stop=stop, on_batch=on_batch)
            record_embedding_totals(engine, run_id, used.model_id, result.embedding)
            if stop(force=True):
                return _cancelled(engine, run_id, result, "embed", stage_start, say)
            _done(engine, run_id, result, "embed", stage_start, say, f"{result.embedding.embedded} chunks")
            if result.embedding.failed:
                status = "partial"

        # -- statistics ---------------------------------------------------------------------------
        stage_name = "analyze"
        stage_start = time.monotonic()
        update_stage(engine, run_id, "analyze", state="running", progress=0.0, detail="refreshing statistics")
        with transaction(engine) as connection:
            analyze(connection)
        _done(engine, run_id, result, "analyze", stage_start, say, "statistics refreshed")

        finish_run(
            engine, run_id, status, None if status == "success" else "some chunks could not be embedded"
        )
        result.status = status
    except BaseException as exc:
        cancelled = isinstance(exc, KeyboardInterrupt)
        try:
            update_stage(engine, run_id, stage_name, state="failed")
            finish_run(
                engine,
                run_id,
                "cancelled" if cancelled else "failed",
                "interrupted from the keyboard" if cancelled else f"{type(exc).__name__}: {exc}"[:500],
            )
        finally:
            result.status = "cancelled" if cancelled else "failed"
        raise
    finally:
        result.total_seconds = time.monotonic() - started
    return result


def _cancelled(
    engine: Engine | Connection,
    run_id: UUID,
    result: PipelineResult,
    stage: str,
    started: float,
    say: Callable[[str], None],
) -> PipelineResult:
    """Close a cancelled run: the stage stops where it is and loaded data stays. The status is ``partial``
    when records were written (a usable partial result), ``cancelled`` when nothing was (D-33)."""
    seconds = time.monotonic() - started
    result.seconds[stage] = seconds
    update_stage(engine, run_id, stage, state="done", seconds=seconds, detail="stopped by cancel request")
    wrote = result.upsert.records > 0 or (result.embedding is not None and result.embedding.embedded > 0)
    status = "partial" if wrote else "cancelled"
    finish_run(engine, run_id, status, "cancelled on request")
    result.status = status
    result.cancelled = True
    say(f"cancelled during {stage}; what was loaded stays in the database")
    return result


def _done(
    engine: Engine | Connection,
    run_id: UUID,
    result: PipelineResult,
    name: str,
    started: float,
    say: Callable[[str], None],
    detail: str,
) -> None:
    seconds = time.monotonic() - started
    result.seconds[name] = seconds
    update_stage(engine, run_id, name, state="done", progress=1.0, detail=detail, seconds=seconds)
    say(f"stage {name} finished in {seconds:.0f} s")
