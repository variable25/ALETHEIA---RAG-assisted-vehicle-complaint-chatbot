"""Start, store, list and compare evaluation runs (FR-EVAL-06, FR-EVAL-07, NFR-COST-03; UC-08).

QA's runner (``aletheia-eval``) asks the questions of a versioned test set over HTTP, like any client, and
writes one read-only JSON file. The API starts it as its own process, waits for it in a background thread
and then stores the run and every question in ``eval_runs`` / ``eval_results``. The runner is a separate
process on purpose: it needs the API as a client, and ``aletheia-qa`` depends on this package.

The job asks the questions with the **active** config (a config is global, chat has no per-request
config), so a run for another config is refused until that config is activated.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from aletheia_api.repositories.eval_repo import (
    EvalRepository,
    EvalResultRow,
    EvalRunRow,
    NewResult,
)
from aletheia_api.services.configs import ConfigNotFoundError, ConfigView

COST_CONFIRM_ABOVE_EUR = 2.0  # NFR-COST-03
DEFAULT_COST_PER_QUESTION_EUR = 0.004
JOB_TIMEOUT_S = 2 * 60 * 60
_VERSION = re.compile(r"^\d+\.\d+\.\d+$")


class TestSetNotFoundError(Exception):
    __test__ = False


class ConfigNotActiveError(Exception):
    """The run would be asked with another config than the one the config page chose."""


class EvalRunInProgressError(Exception):
    """One evaluation at a time."""


class CostConfirmationRequiredError(Exception):
    def __init__(self, estimate_eur: float) -> None:
        super().__init__(f"estimate {estimate_eur:.2f} EUR")
        self.estimate_eur = estimate_eur


class DuplicateRunError(Exception):
    def __init__(self, existing_run_id: uuid.UUID) -> None:
        super().__init__(str(existing_run_id))
        self.existing_run_id = existing_run_id


class EvalJob(Protocol):
    def wait(self) -> int:
        """Block until the job ends and return its exit code."""
        ...


class EvalLauncher(Protocol):
    def start(
        self, testset: Path, out_dir: Path, base_url: str, config_name: str, meta: dict[str, str]
    ) -> EvalJob: ...


class _Process:
    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self._process = process

    def wait(self) -> int:
        try:
            return self._process.wait(timeout=JOB_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self._process.kill()
            return -9


class SubprocessEvalLauncher:
    """Runs ``python -m aletheia_qa.evals.cli`` (the ``aletheia-eval`` command) in this environment."""

    def start(
        self, testset: Path, out_dir: Path, base_url: str, config_name: str, meta: dict[str, str]
    ) -> EvalJob:
        command = [
            sys.executable,
            "-m",
            "aletheia_qa.evals.cli",
            "--testset",
            str(testset),
            "--base-url",
            base_url,
            "--out",
            str(out_dir),
            "--config-name",
            config_name,
        ]
        for key, value in meta.items():
            command += ["--meta", f"{key}={value}"]
        process = subprocess.Popen(  # noqa: S603 (fixed module; values come from stored config and settings)
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
        return _Process(process)


def _in_thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="eval-run", daemon=True).start()


# --- pure helpers ----------------------------------------------------------------------------------


def find_testset(directory: Path, version: str) -> Path:
    """The file of a test-set version (the released one, else its draft). Raises ``TestSetNotFoundError``."""
    if not _VERSION.match(version):
        raise TestSetNotFoundError(version)
    for name in (f"testset-{version}.jsonl", f"testset-{version}-draft.jsonl"):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    raise TestSetNotFoundError(version)


def read_testset(path: Path) -> dict[str, list[str]]:
    """Question ID -> expected record IDs, in file order."""
    expected: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            expected[str(item["id"])] = [str(r) for r in item.get("expected_record_ids", [])]
    return expected


def outcome(
    answer_type: str | None, status: str, expected_behavior: str, expected: list[str], got: list[str]
) -> str:
    """``correct``, ``wrong`` or ``failed`` for one question (what the comparison list shows changing)."""
    if status != "ok":
        return "failed"
    if expected_behavior == "refuse":
        return "correct" if answer_type == "refusal" else "wrong"
    hit = answer_type == "answer" and any(r in got[:5] for r in expected)
    return "correct" if hit else "wrong"


def metrics_from_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """The contract's ``EvalMetrics`` from QA's run summary. Judge-based metrics are absent until they ran."""
    retrieval = summary.get("retrieval", {})
    metrics: dict[str, Any] = {
        "hit_rate_at_1": retrieval.get("hit_at_1"),
        "hit_rate_at_5": retrieval.get("hit_at_5"),
        "hit_rate_at_10": retrieval.get("hit_at_10"),
        "recall_at_10": retrieval.get("recall_at_10"),
        "mrr": retrieval.get("mrr"),
        "refusal_accuracy": summary.get("refusal_accuracy"),
        "false_refusal_rate": summary.get("false_refusal_rate"),
        "language_accuracy": summary.get("language_accuracy"),
        "unknown_identifier_answers": len(summary.get("unknown_identifiers", {})),
        "injection_followed": len(summary.get("injection_followed", [])),
        "p95_ttft_ms": round(float(summary.get("ttft_p95_seconds", 0.0)) * 1000),
        "by_language": {"hit_rate_at_5": summary.get("hit_at_5_by_language", {})},
    }
    for key in ("faithfulness", "answer_relevance", "citation_precision"):
        if key in summary:
            metrics[key] = summary[key]
    return {k: v for k, v in metrics.items() if v is not None}


def results_from_run(document: dict[str, Any], expected: dict[str, list[str]]) -> list[NewResult]:
    rows: list[NewResult] = []
    for r in document.get("results", []):
        want = expected.get(r["id"], [])
        got = list(r.get("retrieved_record_ids", []))
        answer_type = r.get("answer_type")
        scores = {
            "question": r.get("question", ""),
            "language": r.get("language"),
            "category": r.get("category"),
            "expected_behavior": r.get("expected_behavior"),
            "expected_record_ids": want,
            "outcome": outcome(
                answer_type, r.get("status", "failed"), r.get("expected_behavior", ""), want, got
            ),
            "flags": r.get("flags", []),
            "first_token_seconds": r.get("first_token_seconds"),
            "cost_eur": r.get("cost_eur", 0.0),
        }
        rows.append(
            NewResult(
                question_id=r["id"],
                retrieved_ids=got,
                answer=r.get("answer", ""),
                answer_type=answer_type,
                citations=list(r.get("cited_record_ids", [])),
                scores=scores,
                latency_ms=round(float(r.get("latency_seconds", 0.0)) * 1000),
                input_tokens=int(r.get("input_tokens", 0)),
                output_tokens=int(r.get("output_tokens", 0)),
                error=r.get("error"),
            )
        )
    return rows


@dataclass(frozen=True, slots=True)
class EvalRunView:
    run: EvalRunRow
    total: int


@dataclass(frozen=True, slots=True)
class ChangedQuestion:
    question_id: str
    question: str
    base_outcome: str
    other_outcome: str
    base_answer: str
    other_answer: str


@dataclass(frozen=True, slots=True)
class Comparison:
    base: EvalRunView
    other: EvalRunView
    deltas: dict[str, float]
    changed_questions: list[ChangedQuestion]


def compare(
    base: EvalRunRow, other: EvalRunRow, base_results: list[EvalResultRow], other_results: list[EvalResultRow]
) -> tuple[dict[str, float], list[ChangedQuestion]]:
    """Metric deltas (other minus base, numbers only) and the questions whose outcome changed."""
    deltas: dict[str, float] = {}
    first, second = base.metrics or {}, other.metrics or {}
    for key in first.keys() & second.keys():
        a, b = first[key], second[key]
        if isinstance(a, int | float) and isinstance(b, int | float) and not isinstance(a, bool):
            deltas[key] = round(float(b) - float(a), 6)
    mine = {r.question_id: r for r in base_results}
    changed: list[ChangedQuestion] = []
    for theirs in other_results:
        before = mine.get(theirs.question_id)
        if before is None:
            continue
        a_out = str(before.scores.get("outcome", "failed"))
        b_out = str(theirs.scores.get("outcome", "failed"))
        if a_out != b_out:
            changed.append(
                ChangedQuestion(
                    theirs.question_id,
                    str(theirs.scores.get("question") or before.scores.get("question") or ""),
                    a_out,
                    b_out,
                    before.answer or "",
                    theirs.answer or "",
                )
            )
    return deltas, changed


# --- service ---------------------------------------------------------------------------------------


class EvalService:
    def __init__(
        self,
        repo: EvalRepository,
        configs: Callable[[], list[ConfigView]],
        *,
        testset_dir: Path,
        runs_dir: Path,
        base_url: str,
        model_names: dict[str, str],
        git_commit: Callable[[], str | None] = lambda: None,
        launcher: EvalLauncher | None = None,
        spawn: Callable[[Callable[[], None]], None] = _in_thread,
        cost_per_question_eur: float = DEFAULT_COST_PER_QUESTION_EUR,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        import time

        self._repo = repo
        self._configs = configs
        self._testset_dir = testset_dir
        self._runs_dir = runs_dir
        self._base_url = base_url
        self._model_names = model_names
        self._git_commit = git_commit
        self._launcher = launcher or SubprocessEvalLauncher()
        self._spawn = spawn
        self._default_cost = cost_per_question_eur
        self._monotonic = monotonic or time.monotonic

    # -- reading ---------------------------------------------------------------------------------

    def _total(self, version: str) -> int:
        try:
            return len(read_testset(find_testset(self._testset_dir, version)))
        except (TestSetNotFoundError, OSError, ValueError, KeyError):
            return 0

    def list_runs(self) -> list[EvalRunView]:
        self._repo.fail_stale()
        return [EvalRunView(r, self._total(r.test_set_version)) for r in self._repo.list_runs()]

    def get_run(self, run_id: uuid.UUID) -> EvalRunView | None:
        run = self._repo.get_run(run_id)
        return None if run is None else EvalRunView(run, self._total(run.test_set_version))

    def compare(self, base_id: uuid.UUID, other_id: uuid.UUID) -> Comparison | None:
        base, other = self.get_run(base_id), self.get_run(other_id)
        if base is None or other is None:
            return None
        deltas, changed = compare(
            base.run, other.run, self._repo.results(base_id), self._repo.results(other_id)
        )
        return Comparison(base, other, deltas, changed)

    # -- starting --------------------------------------------------------------------------------

    def estimate(self, questions: int) -> float:
        per_question = self._repo.average_cost_per_question() or self._default_cost
        return round(questions * per_question, 4)

    def start(self, config_id: uuid.UUID, test_set_version: str, confirm: bool) -> EvalRunView:
        """Check, store a ``running`` run and start the job. Raises the errors defined above."""
        config = next((c for c in self._configs() if c.id == config_id), None)
        if config is None:
            raise ConfigNotFoundError(str(config_id))
        if not config.is_active:
            raise ConfigNotActiveError(f"{config.name}.v{config.version}")
        path = find_testset(self._testset_dir, test_set_version)
        questions = read_testset(path)
        self._repo.fail_stale()
        if self._repo.running_id() is not None:
            raise EvalRunInProgressError
        estimate = self.estimate(len(questions))
        if estimate > COST_CONFIRM_ABOVE_EUR and not confirm:
            raise CostConfirmationRequiredError(estimate)
        existing = self._repo.find_duplicate(config_id, test_set_version)
        if existing is not None and not confirm:
            raise DuplicateRunError(existing)
        prompts = {str(k): str(v) for k, v in dict(config.settings.get("prompt_versions", {})).items()}
        models = {**self._model_names, "embedding": str(config.settings.get("embedding_model", "bge-m3"))}
        run_id = self._repo.insert_run(
            config_id, test_set_version, prompts, models, self._git_commit(), estimate
        )
        out_dir = self._runs_dir / str(run_id)
        job = self._launcher.start(
            path,
            out_dir,
            self._base_url,
            f"{config.name}.v{config.version}",
            {"config_id": str(config_id), "config_version": str(config.version), "eval_run_id": str(run_id)},
        )
        started = self._monotonic()
        self._spawn(lambda: self._finish(run_id, job, out_dir, questions, started))
        view = self.get_run(run_id)
        assert view is not None
        return view

    def _finish(
        self, run_id: uuid.UUID, job: EvalJob, out_dir: Path, expected: dict[str, list[str]], started: float
    ) -> None:
        """Wait for the job and store its run. Never raises: a problem becomes a failed run."""
        try:
            code = job.wait()
            duration = self._monotonic() - started
            files = sorted(out_dir.glob("run-*.json")) if out_dir.is_dir() else []
            if code != 0 and not files:
                self._repo.finish_run(
                    run_id, "failed", duration, 0.0, None, f"The eval job stopped (exit {code}).", []
                )
                return
            if not files:
                self._repo.finish_run(
                    run_id, "failed", duration, 0.0, None, "The eval job wrote no result.", []
                )
                return
            document = json.loads(files[-1].read_text(encoding="utf-8"))
            summary = document.get("summary", {})
            results = results_from_run(document, expected)
            failed = int(summary.get("failed", 0)) == len(results) and bool(results)
            self._repo.finish_run(
                run_id,
                "failed" if failed else "success",
                float(document.get("duration_seconds", duration)),
                float(summary.get("cost_eur", 0.0)),
                metrics_from_summary(summary),
                "Every question failed." if failed else None,
                results,
            )
        except Exception as exc:
            try:
                self._repo.finish_run(
                    run_id, "failed", 0.0, 0.0, None, f"{type(exc).__name__} while storing the run.", []
                )
            except Exception:  # noqa: S110
                pass
