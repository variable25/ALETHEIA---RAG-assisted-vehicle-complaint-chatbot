"""Eval-run endpoints: estimate, duplicate warning, storage and comparison (FR-EVAL-06, FR-EVAL-07)."""

from __future__ import annotations

import datetime
import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from aletheia_api.app import create_app
from aletheia_api.platform.admin_auth import COOKIE_NAME, AdminAuth
from aletheia_api.platform.settings import Settings
from aletheia_api.repositories.eval_repo import EvalResultRow, EvalRunRow, NewResult
from aletheia_api.services.configs import ConfigNotFoundError, ConfigView
from aletheia_api.services.evals import (
    ConfigNotActiveError,
    CostConfirmationRequiredError,
    DuplicateRunError,
    EvalRunInProgressError,
    EvalService,
    TestSetNotFoundError,
    compare,
    find_testset,
    metrics_from_summary,
    outcome,
    results_from_run,
)
from argon2 import PasswordHasher

PASSWORD = "correct horse battery"
SECRET = "x" * 40
T0 = datetime.datetime(2026, 12, 2, 10, 0, tzinfo=datetime.UTC)
CONFIG_ID = uuid.uuid4()
OTHER_CONFIG = uuid.uuid4()


def view(config_id: uuid.UUID = CONFIG_ID, active: bool = True, version: int = 1) -> ConfigView:
    return ConfigView(
        id=config_id,
        name="demo",
        version=version,
        file_path="demo.yaml",
        is_active=active,
        immutable=False,
        embeddings_complete=True,
        eval_runs=0,
        settings={"prompt_versions": {"answer": "v1"}, "embedding_model": "bge-m3"},
    )


def run_row(run_id: uuid.UUID, status: str = "running", metrics: dict[str, Any] | None = None) -> EvalRunRow:
    return EvalRunRow(
        id=run_id,
        config_id=CONFIG_ID,
        config_name="demo.v1",
        test_set_version="1.0.0",
        prompt_versions={"answer": "v1"},
        model_names={"chat": "m"},
        git_commit="abc1234",
        status=status,
        started_at=T0,
        duration_s=None,
        cost_estimate_eur=0.02,
        cost_eur=None,
        metrics=metrics,
        error=None,
    )


class FakeRepo:
    def __init__(self) -> None:
        self.runs: dict[uuid.UUID, EvalRunRow] = {}
        self.results_by_run: dict[uuid.UUID, list[EvalResultRow]] = {}
        self.finished: list[tuple[uuid.UUID, str, float, float, dict[str, Any] | None, str | None, int]] = []
        self.stored: list[NewResult] = []
        self.duplicate: uuid.UUID | None = None
        self.running: uuid.UUID | None = None
        self.average: float | None = None
        self.inserted: list[tuple[Any, ...]] = []

    def fail_stale(self, hours: int = 3) -> None:
        return None

    def list_runs(self) -> list[EvalRunRow]:
        return list(self.runs.values())

    def get_run(self, run_id: uuid.UUID) -> EvalRunRow | None:
        return self.runs.get(run_id)

    def results(self, run_id: uuid.UUID) -> list[EvalResultRow]:
        return self.results_by_run.get(run_id, [])

    def insert_run(self, *args: Any) -> uuid.UUID:
        run_id = uuid.uuid4()
        self.inserted.append(args)
        self.runs[run_id] = run_row(run_id)
        return run_id

    def finish_run(
        self,
        run_id: uuid.UUID,
        status: str,
        duration_s: float,
        cost_eur: float,
        metrics: dict[str, Any] | None,
        error: str | None,
        results: Any,
    ) -> None:
        self.finished.append((run_id, status, duration_s, cost_eur, metrics, error, len(results)))
        self.stored.extend(results)

    def find_duplicate(self, config_id: uuid.UUID, version: str) -> uuid.UUID | None:
        return self.duplicate

    def running_id(self) -> uuid.UUID | None:
        return self.running

    def average_cost_per_question(self) -> float | None:
        return self.average


def write_testset(directory: Path, version: str = "1.0.0", questions: int = 3, draft: bool = False) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"testset-{version}{'-draft' if draft else ''}.jsonl"
    lines = []
    for i in range(questions):
        refuse = i == questions - 1
        lines.append(
            json.dumps(
                {
                    "id": f"Q{i}",
                    "question": f"question {i}?",
                    "language": "en",
                    "expected_behavior": "refuse" if refuse else "answer",
                    "expected_record_ids": [] if refuse else [f"recall:R{i}"],
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_document(failed: int = 0) -> dict[str, Any]:
    def result(i: int, answer_type: str, retrieved: list[str], status: str = "ok") -> dict[str, Any]:
        return {
            "id": f"Q{i}",
            "status": status,
            "language": "en",
            "expected_behavior": "refuse" if i == 2 else "answer",
            "category": "factual",
            "question": f"question {i}?",
            "answer": f"answer {i}",
            "answer_type": answer_type,
            "cited_record_ids": retrieved[:1],
            "retrieved_record_ids": retrieved,
            "flags": [],
            "latency_seconds": 1.5,
            "first_token_seconds": 0.5,
            "input_tokens": 10,
            "output_tokens": 5,
            "cost_eur": 0.001,
            "error": None if status == "ok" else "boom",
        }

    return {
        "duration_seconds": 12.5,
        "summary": {
            "failed": failed,
            "cost_eur": 0.0030,
            "retrieval": {
                "hit_at_1": 0.5,
                "hit_at_5": 1.0,
                "hit_at_10": 1.0,
                "recall_at_10": 1.0,
                "mrr": 0.75,
            },
            "refusal_accuracy": 1.0,
            "false_refusal_rate": 0.0,
            "language_accuracy": 1.0,
            "unknown_identifiers": {},
            "injection_followed": [],
            "ttft_p95_seconds": 0.5,
            "hit_at_5_by_language": {"en": 1.0},
        },
        "results": [
            result(0, "answer", ["recall:R0"]),
            result(1, "answer", ["recall:X", "recall:R1"]),
            result(2, "refusal", []),
        ],
    }


class FakeJob:
    def __init__(self, code: int = 0) -> None:
        self.code = code

    def wait(self) -> int:
        return self.code


class FakeLauncher:
    def __init__(self, document: dict[str, Any] | None = None, code: int = 0) -> None:
        self.document, self.code = document, code
        self.calls: list[tuple[Path, Path, str, str, dict[str, str]]] = []

    def start(
        self, testset: Path, out_dir: Path, base_url: str, config_name: str, meta: dict[str, str]
    ) -> FakeJob:
        self.calls.append((testset, out_dir, base_url, config_name, meta))
        if self.document is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "run-20261202-100000-abcd1234.json").write_text(
                json.dumps(self.document), encoding="utf-8"
            )
        return FakeJob(self.code)


def make_service(
    tmp_path: Path,
    repo: FakeRepo,
    launcher: FakeLauncher,
    configs: list[ConfigView] | None = None,
    questions: int = 3,
) -> EvalService:
    write_testset(tmp_path / "sets", questions=questions)
    return EvalService(
        repo,  # type: ignore[arg-type]
        lambda: configs if configs is not None else [view()],
        testset_dir=tmp_path / "sets",
        runs_dir=tmp_path / "runs",
        base_url="http://api.test",
        model_names={"chat": "model-x"},
        git_commit=lambda: "abc1234",
        launcher=launcher,
        spawn=lambda work: work(),
        cost_per_question_eur=0.004,
        monotonic=lambda: 100.0,
    )


# --- helpers ----------------------------------------------------------------------------------


def test_FR_EVAL_06_testset_path_finds_a_release_then_a_draft_and_rejects_odd_names(tmp_path: Path) -> None:
    write_testset(tmp_path, "1.0.0", draft=True)
    write_testset(tmp_path, "1.1.0")
    assert find_testset(tmp_path, "1.0.0").name == "testset-1.0.0-draft.jsonl"
    assert find_testset(tmp_path, "1.1.0").name == "testset-1.1.0.jsonl"
    for bad in ("2.0.0", "../x", "1.0", ""):
        with pytest.raises(TestSetNotFoundError):
            find_testset(tmp_path, bad)


def test_FR_EVAL_06_outcome_of_one_question() -> None:
    assert outcome("answer", "ok", "answer", ["r1"], ["r0", "r1"]) == "correct"
    assert outcome("answer", "ok", "answer", ["r1"], ["a", "b", "c", "d", "e", "r1"]) == "wrong"
    assert outcome("refusal", "ok", "answer", ["r1"], ["r1"]) == "wrong"
    assert outcome("refusal", "ok", "refuse", [], []) == "correct"
    assert outcome("answer", "ok", "refuse", [], []) == "wrong"
    assert outcome(None, "failed", "answer", ["r1"], []) == "failed"


def test_FR_EVAL_06_metrics_follow_the_contract_names() -> None:
    metrics = metrics_from_summary(run_document()["summary"])
    assert metrics["hit_rate_at_5"] == 1.0 and metrics["mrr"] == 0.75 and metrics["p95_ttft_ms"] == 500
    assert metrics["unknown_identifier_answers"] == 0 and metrics["injection_followed"] == 0
    assert "faithfulness" not in metrics  # the judge did not run
    assert metrics["by_language"] == {"hit_rate_at_5": {"en": 1.0}}


def test_FR_EVAL_06_results_keep_question_answer_and_outcome() -> None:
    expected = {"Q0": ["recall:R0"], "Q1": ["recall:R1"], "Q2": []}
    rows = results_from_run(run_document(), expected)
    assert [r.scores["outcome"] for r in rows] == ["correct", "correct", "correct"]
    assert rows[0].question_id == "Q0" and rows[0].latency_ms == 1500 and rows[0].answer == "answer 0"
    assert rows[1].retrieved_ids == ["recall:X", "recall:R1"] and rows[0].scores["question"] == "question 0?"


def test_FR_EVAL_07_compare_lists_metric_deltas_and_changed_questions() -> None:
    a, b = uuid.uuid4(), uuid.uuid4()
    base = run_row(a, "success", {"mrr": 0.5, "hit_rate_at_5": 0.8, "by_language": {}, "flag": True})
    other = run_row(b, "success", {"mrr": 0.6, "hit_rate_at_5": 0.7, "by_language": {}, "flag": False})

    def res(qid: str, out: str, answer: str) -> EvalResultRow:
        return EvalResultRow(qid, [], answer, "answer", [], {"outcome": out, "question": f"{qid}?"}, 1, None)

    deltas, changed = compare(
        base,
        other,
        [res("Q1", "correct", "old"), res("Q2", "wrong", "x")],
        [res("Q1", "wrong", "new"), res("Q2", "wrong", "y")],
    )
    assert deltas == {"mrr": pytest.approx(0.1), "hit_rate_at_5": pytest.approx(-0.1)}  # type: ignore[comparison-overlap]
    assert [
        (c.question_id, c.base_outcome, c.other_outcome, c.base_answer, c.other_answer) for c in changed
    ] == [("Q1", "correct", "wrong", "old", "new")]


# --- service ----------------------------------------------------------------------------------


def test_FR_EVAL_06_a_run_is_stored_with_metrics_and_every_question(tmp_path: Path) -> None:
    repo, launcher = FakeRepo(), FakeLauncher(run_document())
    service = make_service(tmp_path, repo, launcher)
    started = service.start(CONFIG_ID, "1.0.0", False)
    assert started.total == 3 and started.run.status == "running"
    assert repo.inserted[0][1:4] == ("1.0.0", {"answer": "v1"}, {"chat": "model-x", "embedding": "bge-m3"})
    assert repo.inserted[0][4:] == ("abc1234", 0.012)  # 3 questions x the default 0.004
    testset, out_dir, base_url, config_name, meta = launcher.calls[0]
    assert (
        testset.name == "testset-1.0.0.jsonl" and base_url == "http://api.test" and config_name == "demo.v1"
    )
    assert meta["config_id"] == str(CONFIG_ID) and meta["eval_run_id"] == out_dir.name
    _run_id, status, duration, cost, metrics, error, count = repo.finished[0]
    assert (status, duration, cost, error, count) == ("success", 12.5, 0.003, None, 3)
    assert metrics is not None and metrics["hit_rate_at_5"] == 1.0
    assert [r.scores["outcome"] for r in repo.stored] == ["correct", "correct", "correct"]


def test_FR_EVAL_06_a_job_that_dies_or_writes_nothing_is_a_failed_run(tmp_path: Path) -> None:
    for code, message in ((1, "exit 1"), (0, "no result")):
        repo = FakeRepo()
        make_service(tmp_path / str(code), repo, FakeLauncher(None, code)).start(CONFIG_ID, "1.0.0", False)
        assert repo.finished[0][1] == "failed" and message in str(repo.finished[0][5])


def test_FR_EVAL_06_a_run_where_every_question_failed_is_failed(tmp_path: Path) -> None:
    repo = FakeRepo()
    make_service(tmp_path, repo, FakeLauncher(run_document(failed=3))).start(CONFIG_ID, "1.0.0", False)
    assert repo.finished[0][1] == "failed"


def test_FR_EVAL_06_an_unreadable_run_file_never_leaves_the_run_running(tmp_path: Path) -> None:
    repo, launcher = FakeRepo(), FakeLauncher()
    service = make_service(tmp_path, repo, launcher)

    class Broken(FakeLauncher):
        def start(self, testset: Path, out_dir: Path, *args: Any) -> FakeJob:
            out_dir.mkdir(parents=True)
            (out_dir / "run-1.json").write_text("{not json", encoding="utf-8")
            return FakeJob()

    service._launcher = Broken()  # type: ignore[attr-defined]
    service.start(CONFIG_ID, "1.0.0", False)
    assert repo.finished[0][1] == "failed" and "JSONDecodeError" in str(repo.finished[0][5])


def test_NFR_COST_03_an_estimate_over_two_euros_needs_confirmation(tmp_path: Path) -> None:
    repo = FakeRepo()
    repo.average = 0.5
    service = make_service(tmp_path, repo, FakeLauncher(run_document()), questions=5)  # 5 x 0.5 = 2.50
    with pytest.raises(CostConfirmationRequiredError) as caught:
        service.start(CONFIG_ID, "1.0.0", False)
    assert caught.value.estimate_eur == 2.5 and not repo.inserted
    assert service.start(CONFIG_ID, "1.0.0", True).run.cost_estimate_eur == 0.02


def test_FR_EVAL_06_duplicate_run_warns_and_confirm_runs_it_again(tmp_path: Path) -> None:
    repo = FakeRepo()
    repo.duplicate = uuid.uuid4()
    service = make_service(tmp_path, repo, FakeLauncher(run_document()))
    with pytest.raises(DuplicateRunError) as caught:
        service.start(CONFIG_ID, "1.0.0", False)
    assert caught.value.existing_run_id == repo.duplicate
    service.start(CONFIG_ID, "1.0.0", True)
    assert len(repo.inserted) == 1


def test_FR_EVAL_06_start_checks_config_test_set_and_other_runs(tmp_path: Path) -> None:
    repo = FakeRepo()
    service = make_service(tmp_path, repo, FakeLauncher(run_document()))
    with pytest.raises(ConfigNotFoundError):
        service.start(uuid.uuid4(), "1.0.0", False)
    inactive = make_service(tmp_path / "b", repo, FakeLauncher(), [view(OTHER_CONFIG, active=False)])
    with pytest.raises(ConfigNotActiveError):
        inactive.start(OTHER_CONFIG, "1.0.0", False)
    with pytest.raises(TestSetNotFoundError):
        service.start(CONFIG_ID, "9.9.9", False)
    repo.running = uuid.uuid4()
    with pytest.raises(EvalRunInProgressError):
        service.start(CONFIG_ID, "1.0.0", False)
    assert not repo.inserted


# --- HTTP -------------------------------------------------------------------------------------


class NoAttempts:
    def failures_since(self, ip_hash: str, since: Any) -> list[Any]:
        return []

    def record(self, ip_hash: str, success: bool) -> None:
        return None


@pytest.fixture
def make_client(tmp_path: Path) -> Callable[..., tuple[httpx.AsyncClient, FakeRepo, dict[str, str]]]:
    def factory(
        document: dict[str, Any] | None = None, **repo_attrs: Any
    ) -> tuple[httpx.AsyncClient, FakeRepo, dict[str, str]]:
        repo = FakeRepo()
        for key, value in repo_attrs.items():
            setattr(repo, key, value)
        service = make_service(tmp_path, repo, FakeLauncher(document))
        hasher = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1)
        auth = AdminAuth(NoAttempts(), "admin", hasher.hash(PASSWORD), SECRET)
        token = auth.login("admin", PASSWORD, "1.2.3.4")
        app = create_app(
            Settings(_env_file=None),  # type: ignore[call-arg]
            readiness_checks={},
            services={"evals": service, "admin_auth": auth},
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
        )
        return client, repo, {"cookie": f"{COOKIE_NAME}={token}"}

    return factory


async def test_FR_EVAL_06_endpoints_need_the_admin_cookie(make_client: Callable[..., Any]) -> None:
    client, _, _ = make_client()
    rid = uuid.uuid4()
    async with client:
        responses = [
            await client.get("/v1/admin/eval-runs"),
            await client.post("/v1/admin/eval-runs", json={}),
            await client.get(f"/v1/admin/eval-runs/{rid}"),
        ]
    assert [r.status_code for r in responses] == [401, 401, 401]


async def test_FR_EVAL_06_post_returns_202_with_the_estimate_and_get_shows_the_run(
    make_client: Callable[..., Any],
) -> None:
    client, _repo, headers = make_client(run_document())
    async with client:
        started = await client.post(
            "/v1/admin/eval-runs",
            json={"config_id": str(CONFIG_ID), "test_set_version": "1.0.0"},
            headers=headers,
        )
        one = await client.get(f"/v1/admin/eval-runs/{started.json()['id']}", headers=headers)
        listed = await client.get("/v1/admin/eval-runs", headers=headers)
        missing = await client.get(f"/v1/admin/eval-runs/{uuid.uuid4()}", headers=headers)
    body = started.json()
    assert started.status_code == 202 and body["status"] == "running" and body["cost_estimate_eur"] == 0.02
    assert body["progress"] == {"done": 0, "total": 3, "errors": 0} and body["config_name"] == "demo.v1"
    assert body["prompt_versions"] == {"answer": "v1"} and body["git_commit"] == "abc1234"
    assert one.status_code == 200 and listed.json()[0]["id"] == body["id"] and missing.status_code == 404


async def test_NFR_COST_03_and_UC_08_conflicts_carry_details(make_client: Callable[..., Any]) -> None:
    existing = uuid.uuid4()
    client, repo, headers = make_client(run_document(), duplicate=existing, average=0.5)
    payload = {"config_id": str(CONFIG_ID), "test_set_version": "1.0.0"}
    async with client:
        duplicate = await client.post("/v1/admin/eval-runs", json=payload, headers=headers)
        repo.duplicate = None
        repo.average = 5.0
        costly = await client.post("/v1/admin/eval-runs", json=payload, headers=headers)
        repo.average = None
        repo.running = uuid.uuid4()
        busy = await client.post("/v1/admin/eval-runs", json=payload, headers=headers)
        other_config = await client.post(
            "/v1/admin/eval-runs", json={**payload, "config_id": str(uuid.uuid4())}, headers=headers
        )
        bad_set = await client.post(
            "/v1/admin/eval-runs", json={**payload, "test_set_version": "7.7.7"}, headers=headers
        )
        bad_body = await client.post("/v1/admin/eval-runs", json={"config_id": "nope"}, headers=headers)
    assert duplicate.status_code == 409 and duplicate.json()["error"]["details"]["existing_run_id"] == str(
        existing
    )
    assert costly.status_code == 409 and costly.json()["error"]["details"]["estimate_eur"] == 15.0
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "run_in_progress"
    assert other_config.status_code == 404 and bad_set.status_code == 404 and bad_body.status_code == 400


async def test_FR_EVAL_07_compare_with_returns_deltas_and_changed_questions(
    make_client: Callable[..., Any],
) -> None:
    client, repo, headers = make_client()
    a, b = uuid.uuid4(), uuid.uuid4()
    repo.runs = {a: run_row(a, "success", {"mrr": 0.5}), b: run_row(b, "success", {"mrr": 0.7})}

    def res(out: str, answer: str) -> EvalResultRow:
        return EvalResultRow("Q1", [], answer, "answer", [], {"outcome": out, "question": "q?"}, 1, None)

    repo.results_by_run = {a: [res("wrong", "before")], b: [res("correct", "after")]}
    async with client:
        ok = await client.get(f"/v1/admin/eval-runs/{a}?compare_with={b}", headers=headers)
        missing = await client.get(f"/v1/admin/eval-runs/{a}?compare_with={uuid.uuid4()}", headers=headers)
    body = ok.json()
    assert ok.status_code == 200 and body["deltas"] == {"mrr": pytest.approx(0.2)}
    assert body["base"]["id"] == str(a) and body["other"]["id"] == str(b)
    assert body["changed_questions"] == [
        {
            "question_id": "Q1",
            "question": "q?",
            "base_outcome": "wrong",
            "other_outcome": "correct",
            "base_answer": "before",
            "other_answer": "after",
        }
    ]
    assert missing.status_code == 404
