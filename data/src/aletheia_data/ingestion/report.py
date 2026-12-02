"""The ingestion report (FR-ING-09) and the run progress (FR-ADM-02), read from ``ingestion_runs``.

``load_report`` turns one row of ``ingestion_runs`` into a :class:`RunReport` that has the shape of the
``IngestionRun`` schema of the API contract, so the API can return it as it is. The same function serves a
running run (progress, current stage) and a finished one (the report).

Stages. The pipeline works in four stages; the contract names six. The mapping is fixed here:

| pipeline stage | contract stage(s) | note |
|---|---|---|
| ``download`` | ``download`` | |
| ``records`` | ``parse``, ``normalise``, ``chunk`` | one streaming pass; the three share it |
| ``embed`` | ``embed`` | |
| ``analyze`` | ``index`` | statistics refresh (indexes are maintained as rows are inserted) |

Counts. ``read = inserted + updated + unchanged + rejected`` (FR-ING-09 criterion 1). ``rejected`` is every
record that was read but not stored: rows the parser rejected plus records that failed validation. Records
outside the load scope are not "read" for this purpose; they are reported separately as ``out_of_scope``.
``balanced`` is true when what the upsert stored (inserted + updated + unchanged) equals what the record
builder produced (``records_built``), so no record is lost or counted twice between the two stages.

Cost. BGE-M3 runs locally, so the estimated cost is 0; tokens are the chunker's token count of the embedded
chunks. A hosted model would add its price here.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, Final, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict
from sqlalchemy import Connection, Engine, text

from .runs import transaction

StageState = Literal["waiting", "running", "done", "failed"]

# contract stage -> pipeline stage that holds its progress
CONTRACT_STAGES: Final[tuple[tuple[str, str], ...]] = (
    ("download", "download"),
    ("parse", "records"),
    ("normalise", "records"),
    ("chunk", "records"),
    ("embed", "embed"),
    ("index", "analyze"),
)

_SQL = """
SELECT id, status::text, scope, started_at, finished_at, stage_timings, counts, unmapped_components,
       pii_replacements, tokens, cost_eur, error, cancel_requested_at
FROM ingestion_runs
"""


class StageReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    state: StageState
    progress: float
    detail: str = ""
    seconds: float = 0.0


class CountsReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    read: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    rejected: int = 0
    out_of_scope: int = 0
    chunks: int = 0
    embeddings: int = 0
    embeddings_failed: int = 0


class RunReport(BaseModel):
    """One ingestion run: progress while it runs, the report when it is finished."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    status: str
    scope: dict[str, Any]
    started_at: datetime
    finished_at: datetime | None
    duration_seconds: float | None
    current_stage: str | None
    stages: list[StageReport]
    counts: CountsReport
    balanced: bool
    unmapped_components: list[str]
    pii_replacements: int
    tokens: int
    cost_eur: float
    embedding_model: str | None
    partial: bool
    cancel_requested: bool = False
    error: str | None


def _as_int(counts: Mapping[str, Any], key: str) -> int:
    value = counts.get(key, 0)
    return int(value) if isinstance(value, int | float) else 0


def build_counts(counts: Mapping[str, Any]) -> CountsReport:
    inserted = _as_int(counts, "records_inserted")
    updated = _as_int(counts, "records_updated")
    unchanged = _as_int(counts, "records_unchanged")
    rejected = _as_int(counts, "records_rejected")
    return CountsReport(
        read=inserted + updated + unchanged + rejected,
        inserted=inserted,
        updated=updated,
        unchanged=unchanged,
        rejected=rejected,
        out_of_scope=_as_int(counts, "records_out_of_scope"),
        chunks=_as_int(counts, "chunks_written"),
        embeddings=_as_int(counts, "embeddings_written"),
        embeddings_failed=_as_int(counts, "embeddings_failed"),
    )


def _balanced(counts: Mapping[str, Any], report: CountsReport) -> bool:
    if "records_built" not in counts:
        return True
    return _as_int(counts, "records_built") == report.inserted + report.updated + report.unchanged


def build_stages(stage_timings: Mapping[str, Any], status: str) -> tuple[list[StageReport], str | None]:
    """The six contract stages and the name of the running one (``None`` when nothing is running)."""
    stages: list[StageReport] = []
    current: str | None = None
    for contract_name, pipeline_name in CONTRACT_STAGES:
        entry = stage_timings.get(pipeline_name)
        if entry is None and pipeline_name == "embed":
            entry = stage_timings.get("embedding")  # runs from before progress was recorded
        if not isinstance(entry, dict):
            stages.append(StageReport(name=contract_name, state="waiting", progress=0.0))
            continue
        state: StageState = entry.get("state", "done")
        if state == "running" and status == "running":
            current = current or contract_name
        elif state == "running":
            state = "failed" if status in ("failed",) else "done"
        stages.append(
            StageReport(
                name=contract_name,
                state=state,
                progress=float(entry.get("progress", 1.0 if state == "done" else 0.0)),
                detail=str(entry.get("detail", "")),
                seconds=float(entry.get("seconds", 0.0)),
            )
        )
    return stages, current


def report_from_row(row: Any, now: datetime | None = None) -> RunReport:
    """Build a report from one ``ingestion_runs`` row (columns in the order of ``_SQL``)."""
    (
        run_id,
        status,
        scope,
        started,
        finished,
        timings,
        counts,
        unmapped,
        pii,
        tokens,
        cost,
        error,
        cancel_at,
    ) = row
    timings = timings or {}
    stages, current = build_stages(timings, status)
    counts_report = build_counts(counts or {})
    duration: float | None = None
    if finished is not None:
        duration = (finished - started).total_seconds()
    elif now is not None:
        duration = (now - started).total_seconds()
    embedding = timings.get("embedding")
    model = embedding.get("model") if isinstance(embedding, dict) else None
    return RunReport(
        id=run_id,
        status=status,
        scope=scope,
        started_at=started,
        finished_at=finished,
        duration_seconds=duration,
        current_stage=current,
        stages=stages,
        counts=counts_report,
        balanced=_balanced(counts or {}, counts_report),
        unmapped_components=list(unmapped or []),
        pii_replacements=int(pii or 0),
        tokens=int(tokens or 0),
        cost_eur=float(cost or 0),
        embedding_model=model if isinstance(model, str) else None,
        partial=status in ("partial", "cancelled", "failed") and counts_report.read > 0,
        cancel_requested=cancel_at is not None,
        error=error,
    )


def load_report(target: Engine | Connection, run_id: UUID) -> RunReport | None:
    """The report of one run, or ``None`` when there is no such run."""
    with transaction(target) as connection:
        row = connection.execute(text(_SQL + "WHERE id = :id"), {"id": run_id}).first()
        now = connection.execute(text("SELECT now()")).scalar_one()
    return None if row is None else report_from_row(row, now)


def list_reports(target: Engine | Connection, limit: int = 20) -> list[RunReport]:
    """The newest runs first."""
    with transaction(target) as connection:
        rows = connection.execute(text(_SQL + "ORDER BY started_at DESC LIMIT :n"), {"n": limit}).all()
        now = connection.execute(text("SELECT now()")).scalar_one()
    return [report_from_row(row, now) for row in rows]


def format_report(report: RunReport) -> str:
    """The report as plain text (the ``aletheia-ingest --report`` output)."""
    lines = [
        f"Run {report.id}: {report.status}" + (" (partial result)" if report.partial else ""),
        f"  started {report.started_at:%Y-%m-%d %H:%M:%S}"
        + (f", finished {report.finished_at:%H:%M:%S}" if report.finished_at else ", still running")
        + (f", {report.duration_seconds / 60:.1f} min" if report.duration_seconds is not None else ""),
        "  stages:",
    ]
    for stage in report.stages:
        lines.append(
            f"    {stage.name:<9} {stage.state:<8} {stage.progress * 100:5.1f} %  "
            f"{stage.seconds:7.1f} s  {stage.detail}"
        )
    c = report.counts
    lines += [
        f"  records read {c.read} = inserted {c.inserted} + updated {c.updated} + unchanged {c.unchanged}"
        f" + rejected {c.rejected}  (balanced: {report.balanced}; out of scope: {c.out_of_scope})",
        f"  chunks created {c.chunks}, embeddings created {c.embeddings} (failed {c.embeddings_failed})",
        f"  tokens {report.tokens}, estimated cost {report.cost_eur:.4f} EUR, model {report.embedding_model}",
        f"  PII replacements {report.pii_replacements}, "
        f"unmapped components {len(report.unmapped_components)}",
    ]
    if report.error:
        lines.append(f"  error: {report.error}")
    return chr(10).join(lines)
