"""Evaluation runs and their per-question results (FR-EVAL-06, FR-EVAL-07).

``eval_runs`` and ``eval_results`` are written by the API role. A finished run is never changed again
(FR-EVAL-06: stored runs are read-only): the service writes the run once, when the job ends.
Synchronous: call with ``asyncio.to_thread``.
"""

from __future__ import annotations

import datetime
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from psycopg import sql
from psycopg.types.json import Jsonb

from aletheia_api.repositories.chunk_repo import ConnectionFactory, translate_db_errors

_LIST = sql.SQL(
    """SELECT r.id, r.config_id, c.name || '.v' || c.version, r.test_set_version, r.prompt_versions,
       r.model_names, r.git_commit, r.status::text, r.started_at, r.duration_s, r.cost_estimate_eur,
       r.cost_eur, r.metrics, r.error,
       (SELECT count(*) FROM eval_results e WHERE e.eval_run_id = r.id),
       (SELECT count(*) FROM eval_results e WHERE e.eval_run_id = r.id AND e.error IS NOT NULL)
       FROM eval_runs r JOIN pipeline_configs c ON c.id = r.config_id"""
)
_INSERT = sql.SQL(
    """INSERT INTO eval_runs (config_id, test_set_version, prompt_versions, model_names, git_commit,
                              cost_estimate_eur)
       VALUES (%(config)s, %(version)s, %(prompts)s, %(models)s, %(commit)s, %(estimate)s) RETURNING id"""
)
_FINISH = sql.SQL(
    """UPDATE eval_runs SET status = %(status)s::eval_status, duration_s = %(duration)s,
              cost_eur = %(cost)s, metrics = %(metrics)s, error = %(error)s
       WHERE id = %(id)s AND status = 'running'"""
)
_RESULT = sql.SQL(
    """INSERT INTO eval_results (eval_run_id, question_id, retrieved_ids, answer, answer_type, citations,
                                 scores, latency_ms, input_tokens, output_tokens, error)
       VALUES (%(run)s, %(qid)s, %(retrieved)s, %(answer)s, %(type)s::answer_type, %(citations)s,
               %(scores)s, %(latency)s, %(tin)s, %(tout)s, %(error)s)
       ON CONFLICT (eval_run_id, question_id) DO NOTHING"""
)
_RESULTS = sql.SQL(
    """SELECT question_id, retrieved_ids, answer, answer_type::text, citations, scores, latency_ms, error
       FROM eval_results WHERE eval_run_id = %(id)s ORDER BY question_id"""
)
_DUPLICATE = sql.SQL(
    """SELECT id FROM eval_runs WHERE config_id = %(config)s AND test_set_version = %(version)s
       AND status <> 'failed' ORDER BY started_at DESC LIMIT 1"""
)
_RUNNING = sql.SQL("SELECT id FROM eval_runs WHERE status = 'running' LIMIT 1")
_STALE = sql.SQL(
    """UPDATE eval_runs SET status = 'failed', error = 'The run was interrupted (the API restarted).',
              duration_s = extract(epoch FROM now() - started_at)
       WHERE status = 'running' AND started_at < now() - make_interval(hours => %(hours)s)"""
)
_AVERAGE = sql.SQL(
    """SELECT avg(cost_eur / nullif(n, 0)) FROM (
         SELECT r.cost_eur, (SELECT count(*) FROM eval_results e WHERE e.eval_run_id = r.id) AS n
         FROM eval_runs r WHERE r.status = 'success' AND r.cost_eur IS NOT NULL
         ORDER BY r.started_at DESC LIMIT 3) t"""
)


@dataclass(frozen=True, slots=True)
class EvalRunRow:
    id: uuid.UUID
    config_id: uuid.UUID
    config_name: str
    test_set_version: str
    prompt_versions: dict[str, Any]
    model_names: dict[str, Any]
    git_commit: str | None
    status: str
    started_at: datetime.datetime
    duration_s: float | None
    cost_estimate_eur: float | None
    cost_eur: float | None
    metrics: dict[str, Any] | None
    error: str | None
    done: int = 0
    errors: int = 0


@dataclass(frozen=True, slots=True)
class EvalResultRow:
    question_id: str
    retrieved_ids: list[str]
    answer: str | None
    answer_type: str | None
    citations: list[Any]
    scores: dict[str, Any]
    latency_ms: int | None
    error: str | None


@dataclass(frozen=True, slots=True)
class NewResult:
    question_id: str
    retrieved_ids: list[str]
    answer: str
    answer_type: str | None
    citations: list[str]
    scores: dict[str, Any]
    latency_ms: int
    input_tokens: int
    output_tokens: int
    error: str | None


def _num(value: Any) -> float | None:
    return None if value is None else float(value)


def _run(r: Any) -> EvalRunRow:
    return EvalRunRow(
        id=r[0],
        config_id=r[1],
        config_name=r[2],
        test_set_version=r[3],
        prompt_versions=dict(r[4] or {}),
        model_names=dict(r[5] or {}),
        git_commit=r[6],
        status=r[7],
        started_at=r[8],
        duration_s=_num(r[9]),
        cost_estimate_eur=_num(r[10]),
        cost_eur=_num(r[11]),
        metrics=dict(r[12]) if r[12] is not None else None,
        error=r[13],
        done=int(r[14]),
        errors=int(r[15]),
    )


class EvalRepository:
    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    def list_runs(self) -> list[EvalRunRow]:
        query = _LIST + sql.SQL(" ORDER BY r.started_at DESC")
        with translate_db_errors("eval_list"), self._connect() as conn:
            return [_run(r) for r in conn.execute(query).fetchall()]

    def get_run(self, run_id: uuid.UUID) -> EvalRunRow | None:
        query = _LIST + sql.SQL(" WHERE r.id = %(id)s")
        with translate_db_errors("eval_get"), self._connect() as conn:
            row = conn.execute(query, {"id": run_id}).fetchone()
        return None if row is None else _run(row)

    def results(self, run_id: uuid.UUID) -> list[EvalResultRow]:
        with translate_db_errors("eval_results"), self._connect() as conn:
            rows = conn.execute(_RESULTS, {"id": run_id}).fetchall()
        return [
            EvalResultRow(r[0], list(r[1] or []), r[2], r[3], list(r[4] or []), dict(r[5] or {}), r[6], r[7])
            for r in rows
        ]

    def insert_run(
        self,
        config_id: uuid.UUID,
        test_set_version: str,
        prompt_versions: dict[str, str],
        model_names: dict[str, str],
        git_commit: str | None,
        cost_estimate_eur: float,
    ) -> uuid.UUID:
        params = {
            "config": config_id,
            "version": test_set_version,
            "prompts": Jsonb(prompt_versions),
            "models": Jsonb(model_names),
            "commit": git_commit,
            "estimate": cost_estimate_eur,
        }
        with translate_db_errors("eval_insert"), self._connect() as conn:
            row = conn.execute(_INSERT, params).fetchone()
        assert row is not None
        return row[0]

    def finish_run(
        self,
        run_id: uuid.UUID,
        status: str,
        duration_s: float,
        cost_eur: float,
        metrics: dict[str, Any] | None,
        error: str | None,
        results: Sequence[NewResult],
    ) -> None:
        """Close a running run once, with all its results, in one transaction."""
        with translate_db_errors("eval_finish"), self._connect() as conn, conn.transaction():
            done = conn.execute(
                _FINISH,
                {
                    "status": status,
                    "duration": duration_s,
                    "cost": cost_eur,
                    "metrics": Jsonb(metrics) if metrics is not None else None,
                    "error": error,
                    "id": run_id,
                },
            )
            if not done.rowcount:
                return  # already closed: stored runs never change (FR-EVAL-06)
            for r in results:
                conn.execute(
                    _RESULT,
                    {
                        "run": run_id,
                        "qid": r.question_id,
                        "retrieved": r.retrieved_ids,
                        "answer": r.answer,
                        "type": r.answer_type,
                        "citations": Jsonb(r.citations),
                        "scores": Jsonb(r.scores),
                        "latency": r.latency_ms,
                        "tin": r.input_tokens,
                        "tout": r.output_tokens,
                        "error": r.error,
                    },
                )

    def find_duplicate(self, config_id: uuid.UUID, test_set_version: str) -> uuid.UUID | None:
        with translate_db_errors("eval_duplicate"), self._connect() as conn:
            row = conn.execute(_DUPLICATE, {"config": config_id, "version": test_set_version}).fetchone()
        return None if row is None else row[0]

    def running_id(self) -> uuid.UUID | None:
        with translate_db_errors("eval_running"), self._connect() as conn:
            row = conn.execute(_RUNNING).fetchone()
        return None if row is None else row[0]

    def fail_stale(self, hours: int = 3) -> None:
        """A run still ``running`` after ``hours`` lost its job (the API restarted): mark it failed."""
        with translate_db_errors("eval_stale"), self._connect() as conn:
            conn.execute(_STALE, {"hours": hours})

    def average_cost_per_question(self) -> float | None:
        """Average cost per question of the last three successful runs, for the estimate (NFR-COST-03)."""
        with translate_db_errors("eval_average"), self._connect() as conn:
            row = conn.execute(_AVERAGE).fetchone()
        return None if row is None or row[0] is None else float(row[0])
