"""The ingestion run: download, parse, build, upsert, embed, analyse (FR-ING-01..09, NFR-PERF-05).

``run_pipeline`` is one ingestion run from the NHTSA files to a searchable database. Stages, each timed into
``ingestion_runs.stage_timings``:

1. ``download``: fetch the configured files; when every checksum equals the last successful download the run
   ends as ``no_change`` and nothing else happens (FR-ING-01). Pass ``files`` to use local files instead.
2. ``records``: for each file, parse (scope-filtered while reading), normalise, scrub, build records,
   chunk and upsert in batches (FR-ING-02 to FR-ING-06). Rejected rows are stored in ``rejected_rows``.
3. ``embed``: embed every chunk that has no vector yet (FR-ING-07).
4. ``analyze``: refresh planner statistics so the indexes are used (FR-ING-08).

The run row is created first and always closed: ``success``, ``partial`` (some chunks could not be embedded)
or ``failed`` (with the error). Only one run can be active (database constraint).

Files are recognised by name: ``FLAT_RCL*`` is the recall file, ``COMPLAINTS_RECEIVED*`` a complaint file.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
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
from .runs import finish_run, record_stage, start_run, transaction
from .scope import DEFAULT_SCOPE, LoadScope, ScopeFilter
from .sources import SourcesConfig, file_name_from_url

logger = logging.getLogger(__name__)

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
) -> PipelineResult:
    """One ingestion run on an engine, or on an open connection (the caller owns the transaction, as the
    tests do). ``files`` is a list of ``(original name, local path)`` that skips the download."""
    say = log or (lambda message: logger.info(message))
    run_id = start_run(engine, scope)
    result = PipelineResult(run_id=run_id, status="running")
    started = time.monotonic()
    try:
        # -- download -----------------------------------------------------------------------------
        stage_start = time.monotonic()
        named: list[tuple[str, Path]]
        if files is not None:
            named = list(files)
        else:
            result.fetch = fetch_sources(sources or SourcesConfig(), RawFileStore(engine), run_id, client)
            named = [(file_name_from_url(f.file.source_url), f.file.local_path) for f in result.fetch.files]
        _stage(engine, run_id, result, "download", stage_start, say, files=len(named))
        if result.fetch is not None and result.fetch.no_change:
            finish_run(engine, run_id, "no_change")
            result.status = "no_change"
            result.total_seconds = time.monotonic() - started
            say("no change: every file is identical to the last successful download")
            return result

        # -- records ------------------------------------------------------------------------------
        stage_start = time.monotonic()
        normaliser = Normaliser.from_reference()
        scope_filter = ScopeFilter(scope, aliases=normaliser.aliases)
        builder = RecordBuilder(normaliser, scope_filter)
        store = RecordStore(engine)
        skipped_rows = 0
        for name, path in sorted(named, key=lambda item: file_kind(item[0]) != "recall"):
            kind = file_kind(name)
            provenance = Provenance(source_file=name, retrieved_at=datetime.now(UTC), run_id=run_id)
            file_started = time.monotonic()
            if kind == "recall":
                recall_stream = parse_recalls(path, file_name=name, row_filter=scope_filter.row_filter)
                counts = store.upsert(builder.recalls(recall_stream, provenance))
                stats, rejected = recall_stream.stats, recall_stream.rejected
            else:
                complaint_stream = parse_complaints(path, file_name=name, row_filter=scope_filter.row_filter)
                counts = store.upsert(builder.complaints(complaint_stream, provenance))
                stats, rejected = complaint_stream.stats, complaint_stream.rejected
            result.upsert.add(counts)
            skipped_rows += stats.rows_skipped_filter + stats.rows_skipped_product_type
            result.rows_rejected += stats.rows_rejected
            _store_rejected(engine, run_id, rejected)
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
            extra_counts={"records_rejected": result.rows_rejected},
        )
        _stage(engine, run_id, result, "records", stage_start, say, records=result.upsert.records)

        # -- embeddings ---------------------------------------------------------------------------
        status = "success"
        if embed:
            stage_start = time.monotonic()
            used = embedder or default_embedder()
            stage = EmbeddingStage(engine, used)
            say(f"embedding {stage.pending()} chunks with {used.model_id}")
            result.embedding = stage.run(
                on_batch=lambda r: say(f"embedded {r.embedded} chunks") if r.batches % 50 == 0 else None
            )
            record_embedding_totals(engine, run_id, used.model_id, result.embedding)
            _stage(engine, run_id, result, "embed", stage_start, say, embedded=result.embedding.embedded)
            if result.embedding.failed:
                status = "partial"

        # -- statistics ---------------------------------------------------------------------------
        stage_start = time.monotonic()
        with transaction(engine) as connection:
            analyze(connection)
        _stage(engine, run_id, result, "analyze", stage_start, say)

        finish_run(
            engine, run_id, status, None if status == "success" else "some chunks could not be embedded"
        )
        result.status = status
    except BaseException as exc:
        finish_run(engine, run_id, "failed", f"{type(exc).__name__}: {exc}"[:500])
        result.status = "failed"
        raise
    finally:
        result.total_seconds = time.monotonic() - started
    return result


def _stage(
    engine: Engine | Connection,
    run_id: UUID,
    result: PipelineResult,
    name: str,
    started: float,
    say: Callable[[str], None],
    **extra: object,
) -> None:
    seconds = time.monotonic() - started
    result.seconds[name] = seconds
    # The embedding stage writes its own detailed timing (with the model name); keep that one.
    if name != "embed":
        record_stage(engine, run_id, name, seconds, **extra)
    say(f"stage {name} finished in {seconds:.0f} s")
