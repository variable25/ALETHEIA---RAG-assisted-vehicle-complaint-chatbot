"""The sample seed (DATA-11, NFR-MAIN-04): load the committed sample data into an empty database.

``aletheia-seed`` (or ``python -m aletheia_data.ingestion.seed``) reads the two sample files in
``data/samples/`` (500 recalls and 2,000 complaints of FORD, TESLA and VOLKSWAGEN, model years 2019-2025, in
the original NHTSA layout), runs the same record stage as a real load (parse, normalise, scope, PII scrub,
chunk, upsert) and embeds the chunks with BGE-M3. It works on a CPU (``--cpu``); a GPU is used when there is
one. The seed is idempotent: running it again changes nothing.

Prerequisites: PostgreSQL with the migrations applied (``alembic upgrade head``) and the POSTGRES_* variables
set. The database role is ``aletheia_ingest`` when ``ALETHEIA_INGEST_DB_PASSWORD`` is set, otherwise the
owner. ``--no-embed`` loads the records and chunks only (fast, no model needed).

The first embedding run downloads the BGE-M3 weights (several GB) into ``HF_HOME`` when they are not cached.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final
from uuid import UUID

from sqlalchemy import Connection, Engine, text

from .build_records import Provenance, RecordBuilder
from .embedding import Embedder, EmbeddingResult, EmbeddingStage, default_embedder, record_embedding_totals
from .normalise import Normaliser
from .parse_complaints import parse_complaints
from .parse_recalls import parse_recalls
from .rawstore import engine_from_env
from .recordstore import RecordStore, UpsertCounts, record_run_totals
from .scope import LoadScope, ScopeFilter

logger = logging.getLogger(__name__)

SAMPLE_SCOPE: Final = LoadScope(makes=["FORD", "TESLA", "VOLKSWAGEN"], year_from=2019, year_to=2025)
SAMPLES_DIR: Final = Path(__file__).resolve().parents[3] / "samples"
COMPLAINTS_FILE: Final = "sample_complaints.zip"
RECALLS_FILE: Final = "sample_recalls.zip"


class SeedError(RuntimeError):
    """The seed cannot run (missing sample files, or another ingestion run is active)."""


@dataclass(slots=True)
class SeedResult:
    run_id: UUID
    upsert: UpsertCounts
    embedding: EmbeddingResult | None
    seconds: float


@contextmanager
def _transaction(target: Engine | Connection) -> Iterator[Connection]:
    """A committed transaction on an engine, or the caller's own connection (tests roll it back)."""
    if isinstance(target, Engine):
        with target.begin() as connection:
            yield connection
    else:
        yield target


def _start_run(engine: Engine | Connection, scope: LoadScope) -> UUID:
    with _transaction(engine) as connection:
        active = connection.execute(text("SELECT count(*) FROM ingestion_runs WHERE status = 'running'"))
        if active.scalar_one():
            raise SeedError("another ingestion run is still running; wait for it or cancel it first")
        return connection.execute(
            text("INSERT INTO ingestion_runs (scope) VALUES (CAST(:scope AS jsonb)) RETURNING id"),
            {"scope": json.dumps(scope.to_json())},
        ).scalar_one()


def _finish_run(engine: Engine | Connection, run_id: UUID, status: str, error: str | None = None) -> None:
    with _transaction(engine) as connection:
        connection.execute(
            text(
                "UPDATE ingestion_runs SET status = CAST(:status AS run_status), finished_at = now(), "
                "error = :error WHERE id = :id"
            ),
            {"status": status, "error": error, "id": run_id},
        )


def seed(
    engine: Engine | Connection,
    *,
    samples_dir: Path = SAMPLES_DIR,
    embed: bool = True,
    device: str | None = None,
    embedder: Embedder | None = None,
) -> SeedResult:
    """Load the sample files; embed the chunks unless ``embed`` is false.

    ``embedder`` replaces the BGE-M3 default (tests pass a fake). ``engine`` may be an open connection, in
    which case the caller owns the transaction.
    """
    complaints_path = samples_dir / COMPLAINTS_FILE
    recalls_path = samples_dir / RECALLS_FILE
    for path in (complaints_path, recalls_path):
        if not path.is_file():
            raise SeedError(f"sample file not found: {path}")
    started = time.monotonic()
    run_id = _start_run(engine, SAMPLE_SCOPE)
    try:
        normaliser = Normaliser.from_reference()
        scope = ScopeFilter(SAMPLE_SCOPE, aliases=normaliser.aliases)
        builder = RecordBuilder(normaliser, scope)
        provenance = Provenance(
            source_file="aletheia-sample-seed", retrieved_at=datetime.now(UTC), run_id=run_id
        )
        recalls = parse_recalls(recalls_path, row_filter=scope.row_filter)
        complaints = parse_complaints(complaints_path, row_filter=scope.row_filter)
        store = RecordStore(engine)
        counts = store.upsert(builder.recalls(recalls, provenance))
        counts.add(store.upsert(builder.complaints(complaints, provenance)))
        skipped = recalls.stats.rows_skipped_filter + complaints.stats.rows_skipped_filter
        record_run_totals(
            engine,
            run_id,
            upsert=counts,
            records_out_of_scope=builder.stats.records_out_of_scope + skipped,
            unmapped_components=builder.stats.unmapped_components,
            pii_replacements=builder.stats.pii_replacements,
            extra_counts={"records_rejected": recalls.stats.rows_rejected + complaints.stats.rows_rejected},
        )
        embedding: EmbeddingResult | None = None
        if embed:
            embedder = embedder or default_embedder(device)
            embedding = EmbeddingStage(engine, embedder).run()
            record_embedding_totals(engine, run_id, embedder.model_id, embedding)
            if embedding.failed:
                _finish_run(engine, run_id, "partial", f"{embedding.failed} chunks could not be embedded")
            else:
                _finish_run(engine, run_id, "success")
        else:
            _finish_run(engine, run_id, "success")
    except BaseException as exc:
        _finish_run(engine, run_id, "failed", f"{type(exc).__name__}: {exc}"[:500])
        raise
    return SeedResult(run_id=run_id, upsert=counts, embedding=embedding, seconds=time.monotonic() - started)


def _engine() -> Engine:
    return engine_from_env("ingest" if os.environ.get("ALETHEIA_INGEST_DB_PASSWORD") else "owner")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load the Aletheia sample data (NFR-MAIN-04).")
    parser.add_argument("--no-embed", action="store_true", help="load records and chunks, skip embeddings")
    parser.add_argument("--cpu", action="store_true", help="embed on the CPU even when a GPU is present")
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        result = seed(
            _engine(),
            samples_dir=args.samples_dir,
            embed=not args.no_embed,
            device="cpu" if args.cpu else None,
        )
    except SeedError as exc:
        print(f"seed: {exc}")
        return 2
    counts = result.upsert
    print(
        f"seed: {counts.inserted} records added, {counts.updated} updated, {counts.unchanged} unchanged, "
        f"{counts.chunks_written} chunks written"
    )
    if result.embedding is not None:
        print(
            f"seed: {result.embedding.embedded} chunks embedded, {result.embedding.failed} failed "
            f"({result.embedding.seconds:.0f} s)"
        )
    print(f"seed: done in {result.seconds:.0f} s (run {result.run_id})")
    return 1 if result.embedding is not None and result.embedding.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
