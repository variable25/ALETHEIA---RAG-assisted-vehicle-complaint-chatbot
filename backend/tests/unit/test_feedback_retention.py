"""Feedback (FR-FB-01..03, FR-ADM-05), costs (FR-OBS-02) and the retention job (NFR-PRIV-02)."""

from __future__ import annotations

import asyncio
import datetime
import uuid
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import httpx
import pytest
from aletheia_api.app import create_app
from aletheia_api.jobs.retention import run_forever, run_once
from aletheia_api.platform.admin_auth import COOKIE_NAME, AdminAuth
from aletheia_api.platform.session import COOKIE_NAME as SESSION_COOKIE
from aletheia_api.platform.settings import Settings
from aletheia_api.repositories.feedback_repo import FeedbackRow, MessageContext
from aletheia_api.repositories.retention_repo import STATEMENTS
from aletheia_api.retrieval.models import RetrievalError
from aletheia_api.services.feedback import FeedbackService
from argon2 import PasswordHasher

SESSION = "s" * 40
MESSAGE = uuid.uuid4()
UTC = datetime.UTC
NOW = datetime.datetime(2026, 12, 2, 12, 0, tzinfo=UTC)


class FakeFeedback:
    def __init__(self) -> None:
        self.context: MessageContext | None = MessageContext(
            MESSAGE, uuid.uuid4(), "trace-7", None, "Brake recalls?"
        )
        self.saved: list[tuple[MessageContext, str, list[str], str | None]] = []
        self.rows: list[FeedbackRow] = []
        self.list_args: tuple[Any, ...] | None = None

    def message_context(self, message_id: uuid.UUID, session_id: str) -> MessageContext | None:
        return self.context if message_id == MESSAGE and session_id == SESSION else None

    def upsert(
        self, context: MessageContext, rating: str, reasons: list[str], comment: str | None
    ) -> uuid.UUID:
        self.saved.append((context, rating, reasons, comment))
        return uuid.uuid4()

    def list(
        self,
        rating: str | None = None,
        reason: str | None = None,
        config_id: uuid.UUID | None = None,
        since: datetime.date | None = None,
    ) -> list[FeedbackRow]:
        self.list_args = (rating, reason, config_id, since)
        return self.rows


class FakeCosts:
    def __init__(self, rows: list[tuple[datetime.date, Decimal, int]] | None = None) -> None:
        self.rows = rows or []

    def recent(self, days: int) -> list[tuple[datetime.date, Decimal, int]]:
        return self.rows


class FakeTracer:
    def __init__(self, fail: bool = False) -> None:
        self.scores: list[tuple[str, str, float]] = []
        self.fail = fail

    def score(self, trace_id: str, name: str, value: float) -> None:
        if self.fail:
            raise RuntimeError("langfuse down")
        self.scores.append((trace_id, name, value))


def service(
    feedback: FakeFeedback | None = None, costs: FakeCosts | None = None, tracer: FakeTracer | None = None
) -> tuple[FeedbackService, FakeFeedback, FakeTracer]:
    feedback = feedback or FakeFeedback()
    tracer = tracer or FakeTracer()
    return FeedbackService(feedback, costs or FakeCosts(), tracer, Decimal("1.00")), feedback, tracer


# --- FR-FB ------------------------------------------------------------------------------------


async def test_FR_FB_03_thumbs_down_is_saved_with_reasons_and_scored_on_the_trace() -> None:
    svc, feedback, tracer = service()
    saved = await svc.submit(MESSAGE, SESSION, "down", ["wrong_facts", "wrong_facts", "other"], " too long ")

    assert saved is True
    context, rating, reasons, comment = feedback.saved[0]
    assert (rating, reasons, comment) == ("down", ["wrong_facts", "other"], "too long")
    assert context.trace_id == "trace-7" and context.question == "Brake recalls?"
    assert tracer.scores == [("trace-7", "user_feedback", 0.0)]  # row and score link by the trace ID


async def test_FR_FB_01_thumbs_up_scores_one_and_keeps_no_reasons() -> None:
    svc, feedback, tracer = service()
    await svc.submit(MESSAGE, SESSION, "up", ["wrong_facts"], "")
    assert feedback.saved[0][1:] == ("up", [], None)
    assert tracer.scores == [("trace-7", "user_feedback", 1.0)]


async def test_FR_FB_01_someone_elses_answer_cannot_be_rated() -> None:
    svc, feedback, tracer = service()
    assert await svc.submit(MESSAGE, "o" * 40, "up", [], None) is False
    assert await svc.submit(uuid.uuid4(), SESSION, "up", [], None) is False
    assert feedback.saved == [] and tracer.scores == []


async def test_FR_FB_03_a_tracer_failure_never_loses_the_rating() -> None:
    svc, feedback, _ = service(tracer=FakeTracer(fail=True))
    assert await svc.submit(MESSAGE, SESSION, "down", [], None) is True
    assert len(feedback.saved) == 1


async def test_FR_FB_03_an_answer_without_a_trace_is_saved_without_a_score() -> None:
    feedback = FakeFeedback()
    feedback.context = MessageContext(MESSAGE, uuid.uuid4(), None, None, None)
    svc, _, tracer = service(feedback)
    await svc.submit(MESSAGE, SESSION, "up", [], None)
    assert tracer.scores == []


async def test_FR_OBS_02_costs_show_today_against_the_cap() -> None:
    today = datetime.datetime.now(UTC).date()
    rows = [(today, Decimal("0.40"), 12), (today - datetime.timedelta(days=1), Decimal("0.90"), 30)]
    svc, _, _ = service(costs=FakeCosts(rows))
    costs = await svc.costs()
    assert costs.today.cost_eur == pytest.approx(0.40) and costs.today.calls == 12
    assert costs.cap_eur == 1.0 and costs.remaining_eur == pytest.approx(0.60) and costs.cap_reached is False
    assert [d.calls for d in costs.days] == [12, 30]


async def test_NFR_SEC_08_costs_report_a_reached_cap_and_a_day_without_spend() -> None:
    today = datetime.datetime.now(UTC).date()
    svc, _, _ = service(costs=FakeCosts([(today, Decimal("1.50"), 99)]))
    costs = await svc.costs()
    assert costs.cap_reached is True and costs.remaining_eur == 0.0
    empty, _, _ = service()
    quiet = await empty.costs()
    assert quiet.today.cost_eur == 0.0 and quiet.today.calls == 0 and quiet.cap_reached is False


# --- HTTP -------------------------------------------------------------------------------------

PASSWORD = "pw-for-tests"


@pytest.fixture
def make_client() -> Callable[..., tuple[httpx.AsyncClient, FakeFeedback, str]]:
    def factory(feedback: FakeFeedback | None = None) -> tuple[httpx.AsyncClient, FakeFeedback, str]:
        svc, feedback, _ = service(feedback)

        class NoAttempts:
            def failures_since(self, ip_hash: str, since: Any) -> list[Any]:
                return []

            def record(self, ip_hash: str, success: bool) -> None:
                return None

        auth = AdminAuth(
            NoAttempts(),
            "admin",
            PasswordHasher(time_cost=1, memory_cost=8, parallelism=1).hash(PASSWORD),
            "k" * 32,
        )
        token = auth.login("admin", PASSWORD, "1.2.3.4")
        app = create_app(
            Settings(_env_file=None),  # type: ignore[call-arg]
            readiness_checks={},
            services={"feedback": svc, "admin_auth": auth},
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
        )
        return client, feedback, token

    return factory


def as_session() -> dict[str, str]:
    return {"cookie": f"{SESSION_COOKIE}={SESSION}"}


async def test_FR_FB_01_post_feedback_answers_201(make_client: Callable[..., Any]) -> None:
    client, feedback, _ = make_client()
    async with client:
        response = await client.post(
            "/v1/feedback",
            json={"message_id": str(MESSAGE), "rating": "down", "reasons": ["wrong_facts"], "comment": "x"},
            headers=as_session(),
        )
    assert response.status_code == 201 and response.content == b""
    assert feedback.saved[0][2] == ["wrong_facts"]


async def test_FR_FB_01_rating_without_a_session_or_for_a_foreign_answer_is_404(
    make_client: Callable[..., Any],
) -> None:
    client, feedback, _ = make_client()
    body = {"message_id": str(MESSAGE), "rating": "up"}
    async with client:
        anonymous = await client.post("/v1/feedback", json=body)
        foreign = await client.post(
            "/v1/feedback", json=body, headers={"cookie": f"{SESSION_COOKIE}={'o' * 40}"}
        )
    assert (anonymous.status_code, foreign.status_code) == (404, 404)
    assert feedback.saved == []


@pytest.mark.parametrize(
    "body",
    [
        {"rating": "up"},
        {"message_id": str(MESSAGE)},
        {"message_id": str(MESSAGE), "rating": "meh"},
        {"message_id": str(MESSAGE), "rating": "down", "reasons": ["not a reason"]},
        {"message_id": str(MESSAGE), "rating": "down", "comment": "x" * 501},
        {"message_id": "nope", "rating": "up"},
        {"message_id": str(MESSAGE), "rating": "up", "extra": 1},
    ],
)
async def test_FR_FB_02_invalid_feedback_is_a_400(
    make_client: Callable[..., Any], body: dict[str, Any]
) -> None:
    client, feedback, _ = make_client()
    async with client:
        response = await client.post("/v1/feedback", json=body, headers=as_session())
    assert response.status_code == 400 and feedback.saved == []


async def test_FR_ADM_05_admin_feedback_list_passes_the_filters_and_needs_the_admin_cookie(
    make_client: Callable[..., Any],
) -> None:
    feedback = FakeFeedback()
    feedback.rows = [
        FeedbackRow(
            uuid.uuid4(), MESSAGE, uuid.uuid4(), "down", ["wrong_facts"], None, None, "t", "q?", NOW, NOW
        )
    ]
    client, _, token = make_client(feedback)
    config = uuid.uuid4()
    async with client:
        denied = await client.get("/v1/admin/feedback")
        ok = await client.get(
            f"/v1/admin/feedback?rating=down&reason=wrong_facts&config_id={config}&since=2026-12-01",
            headers={"cookie": f"{COOKIE_NAME}={token}"},
        )
        bad = await client.get("/v1/admin/feedback?rating=meh", headers={"cookie": f"{COOKIE_NAME}={token}"})
    assert denied.status_code == 401 and bad.status_code == 400
    assert ok.status_code == 200
    assert feedback.list_args == ("down", "wrong_facts", config, datetime.date(2026, 12, 1))
    row = ok.json()[0]
    assert row["rating"] == "down" and row["trace_id"] == "t" and "comment" not in row  # nulls left out


async def test_FR_OBS_02_admin_costs_endpoint(make_client: Callable[..., Any]) -> None:
    client, _, token = make_client()
    async with client:
        denied = await client.get("/v1/admin/costs")
        ok = await client.get("/v1/admin/costs", headers={"cookie": f"{COOKIE_NAME}={token}"})
    assert denied.status_code == 401 and ok.status_code == 200
    assert {"today", "cap_eur", "remaining_eur", "cap_reached", "days"} <= set(ok.json())


# --- NFR-PRIV-02: retention -------------------------------------------------------------------


class FakeRetention:
    def __init__(self, error: bool = False) -> None:
        self.error = error
        self.calls = 0

    def run(self) -> dict[str, int]:
        self.calls += 1
        if self.error:
            raise RetrievalError("down")
        return {"conversations_deleted": 3, "feedback_deleted": 1}


def test_NFR_PRIV_02_the_rules_are_30_days_for_chats_90_for_feedback_1_and_2_for_counters() -> None:
    text = {name: str(stmt.as_string()) for name, stmt in STATEMENTS}  # type: ignore[attr-defined]
    assert "interval '30 days'" in text["conversations_deleted"]
    assert "interval '90 days'" in text["feedback_deleted"]
    assert (
        "comment = NULL" in text["feedback_text_removed"]
        and "interval '30 days'" in text["feedback_text_removed"]
    )
    assert "interval '1 day'" in text["login_attempts_deleted"]
    assert "interval '2 days'" in text["rate_limit_buckets_deleted"]


async def test_NFR_PRIV_02_a_run_logs_how_many_rows_each_rule_removed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    retention = FakeRetention()
    with caplog.at_level(logging.INFO, logger="aletheia_api.jobs.retention"):
        counts = await run_once(retention)
    assert counts == {"conversations_deleted": 3, "feedback_deleted": 1}
    record = next(r for r in caplog.records if r.getMessage() == "retention_done")
    assert record.removed == counts and record.total == 4  # type: ignore[attr-defined]


async def test_NFR_PRIV_02_a_database_problem_is_logged_not_raised() -> None:
    assert await run_once(FakeRetention(error=True)) is None


async def test_NFR_PRIV_02_the_loop_runs_then_waits_a_day_or_an_hour_after_a_failure() -> None:
    retention = FakeRetention()
    task = asyncio.create_task(run_forever(lambda: retention, first_delay=0, interval=0.02, retry=0.02))
    await asyncio.sleep(0.12)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert retention.calls >= 2  # it came back after its interval

    failing = FakeRetention(error=True)
    task = asyncio.create_task(run_forever(lambda: failing, first_delay=0, interval=100, retry=0.02))
    await asyncio.sleep(0.12)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert failing.calls >= 2  # retried quickly


async def test_NFR_PRIV_02_the_loop_survives_a_service_that_cannot_be_built() -> None:
    attempts = 0

    def broken() -> FakeRetention:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("no database yet")

    task = asyncio.create_task(run_forever(broken, first_delay=0, interval=100, retry=0.02))
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert attempts >= 2
