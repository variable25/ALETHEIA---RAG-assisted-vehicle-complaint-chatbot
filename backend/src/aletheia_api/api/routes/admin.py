"""``POST /v1/admin/login`` and ``POST /v1/admin/logout`` (FR-ADM-01)."""

from __future__ import annotations

import asyncio
import datetime
import uuid
from typing import Any, Literal

from aletheia_data.ingestion.report import RunReport
from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from aletheia_api.api.deps import require_admin
from aletheia_api.platform.admin_auth import AdminAuth, AdminUser
from aletheia_api.platform.errors import DEFAULT_MESSAGES, ApiError, ErrorCode
from aletheia_api.platform.rate_limit import client_ip
from aletheia_api.platform.settings import Settings
from aletheia_api.retrieval.models import RetrievalError
from aletheia_api.services.configs import ConfigNotFoundError, ConfigView, EmbeddingsIncompleteError
from aletheia_api.services.container import (
    get_admin_auth,
    get_config_registry,
    get_eval_service,
    get_feedback_service,
    get_ingestion_service,
)
from aletheia_api.services.evals import (
    Comparison,
    ConfigNotActiveError,
    CostConfirmationRequiredError,
    DuplicateRunError,
    EvalRunInProgressError,
    EvalRunView,
    TestSetNotFoundError,
)
from aletheia_api.services.feedback import Costs
from aletheia_api.services.ingestion import (
    IngestionStartError,
    RunInProgressError,
    to_api_scope,
    to_load_scope,
)

router = APIRouter(prefix="/admin", tags=["admin"])


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=200)
    password: SecretStr = Field(min_length=1, max_length=500)


@router.post(
    "/login", status_code=204, summary="Admin sign-in; 5 failures in 10 min per IP block it for 15 min"
)
async def login(body: LoginRequest, request: Request) -> Response:
    settings: Settings = request.app.state.settings
    auth: AdminAuth = get_admin_auth(request.app)
    token = await asyncio.to_thread(
        auth.login,
        body.username,
        body.password.get_secret_value(),
        client_ip(request, settings.trust_forwarded_for),
    )
    response = Response(status_code=204)
    auth.set_cookie(response, token)
    return response


@router.post("/logout", status_code=204, summary="Sign out")
async def logout(_: AdminUser = Depends(require_admin)) -> Response:  # noqa: B008 (FastAPI dependency)
    response = Response(status_code=204)
    AdminAuth.clear_cookie(response)
    return response


class PipelineConfigOut(BaseModel):
    id: uuid.UUID
    name: str
    version: int
    file_path: str
    is_active: bool
    immutable: bool
    embeddings_complete: bool
    eval_runs: int
    settings: dict[str, Any]


def _out(view: ConfigView) -> PipelineConfigOut:
    return PipelineConfigOut(**{f: getattr(view, f) for f in PipelineConfigOut.model_fields})


@router.get("/configs", summary="Configs loaded from model/configs/*.yaml (read-only, D-18)")
async def list_configs(request: Request, _: AdminUser = Depends(require_admin)) -> list[PipelineConfigOut]:  # noqa: B008
    views = await asyncio.to_thread(get_config_registry(request.app).list)
    return [_out(v) for v in views]


@router.post("/configs/{config_id}/activate", summary="Make this the active config for new questions")
async def activate_config(
    config_id: uuid.UUID,
    request: Request,
    _: AdminUser = Depends(require_admin),  # noqa: B008
) -> PipelineConfigOut:
    try:
        view = await asyncio.to_thread(get_config_registry(request.app).activate, config_id)
    except ConfigNotFoundError:
        raise ApiError(ErrorCode.NOT_FOUND, DEFAULT_MESSAGES[ErrorCode.NOT_FOUND], 404) from None
    except EmbeddingsIncompleteError:
        raise ApiError(
            ErrorCode.EMBEDDINGS_INCOMPLETE, DEFAULT_MESSAGES[ErrorCode.EMBEDDINGS_INCOMPLETE], 409
        ) from None
    return _out(view)


class FeedbackOut(BaseModel):
    id: uuid.UUID
    message_id: uuid.UUID | None = None
    conversation_id: uuid.UUID | None = None
    rating: str
    reasons: list[str]
    comment: str | None = None
    config_id: uuid.UUID | None = None
    trace_id: str | None = None
    question_text: str | None = None
    created_at: datetime.datetime
    updated_at: datetime.datetime


@router.get("/feedback", summary="Feedback list (FR-ADM-05)", response_model_exclude_none=True)
async def list_feedback(
    request: Request,
    rating: Literal["up", "down"] | None = None,
    reason: str | None = None,
    config_id: uuid.UUID | None = None,
    since: datetime.date | None = None,
    _: AdminUser = Depends(require_admin),  # noqa: B008
) -> list[FeedbackOut]:
    rows = await get_feedback_service(request.app).list(rating, reason, config_id, since)
    return [FeedbackOut(**{f: getattr(r, f) for f in FeedbackOut.model_fields}) for r in rows]


@router.get("/costs", summary="Daily cost totals and today's spend against the cap (FR-OBS-02, NFR-SEC-08)")
async def costs(request: Request, _: AdminUser = Depends(require_admin)) -> Costs:  # noqa: B008
    return await get_feedback_service(request.app).costs()


# --- ingestion runs (FR-ADM-02, UC-09) ---------------------------------------------------------------


class IngestionScopeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    makes: list[str] | Literal["all_light_vehicles"] = "all_light_vehicles"
    year_from: int | None = Field(default=None, ge=1980, le=2100)
    year_to: int | None = Field(default=None, ge=1980, le=2100)


def _run_out(report: RunReport) -> RunReport:
    return report.model_copy(update={"scope": to_api_scope(report.scope)})


def _unavailable() -> ApiError:
    return ApiError(ErrorCode.SERVICE_UNAVAILABLE, DEFAULT_MESSAGES[ErrorCode.SERVICE_UNAVAILABLE], 503)


@router.get("/ingestion-runs", summary="Past and current ingestion runs, newest first")
async def list_ingestion_runs(request: Request, _: AdminUser = Depends(require_admin)) -> list[RunReport]:  # noqa: B008
    try:
        reports = await asyncio.to_thread(get_ingestion_service(request.app).list_runs)
    except RetrievalError:
        raise _unavailable() from None
    return [_run_out(r) for r in reports]


@router.post("/ingestion-runs", status_code=202, summary="Start a run (one at a time)")
async def start_ingestion_run(
    request: Request,
    body: IngestionScopeIn | None = None,
    _: AdminUser = Depends(require_admin),  # noqa: B008
) -> RunReport:
    body = body or IngestionScopeIn()
    try:
        scope = to_load_scope(body.makes, body.year_from, body.year_to)
    except ValueError as exc:
        raise ApiError(ErrorCode.VALIDATION_ERROR, str(exc)[:300], 400) from None
    try:
        report = await asyncio.to_thread(get_ingestion_service(request.app).start, scope)
    except RunInProgressError:
        raise ApiError(ErrorCode.RUN_IN_PROGRESS, DEFAULT_MESSAGES[ErrorCode.RUN_IN_PROGRESS], 409) from None
    except (IngestionStartError, RetrievalError):
        raise _unavailable() from None
    return _run_out(report)


@router.get("/ingestion-runs/{run_id}", summary="Status, stage progress and report (poll every 2 s)")
async def get_ingestion_run(
    run_id: uuid.UUID,
    request: Request,
    _: AdminUser = Depends(require_admin),  # noqa: B008
) -> RunReport:
    try:
        report = await asyncio.to_thread(get_ingestion_service(request.app).get_run, run_id)
    except RetrievalError:
        raise _unavailable() from None
    if report is None:
        raise ApiError(ErrorCode.NOT_FOUND, DEFAULT_MESSAGES[ErrorCode.NOT_FOUND], 404)
    return _run_out(report)


@router.post("/ingestion-runs/{run_id}/cancel", status_code=202, summary="Ask a running run to stop")
async def cancel_ingestion_run(
    run_id: uuid.UUID,
    request: Request,
    _: AdminUser = Depends(require_admin),  # noqa: B008
) -> RunReport:
    service = get_ingestion_service(request.app)
    try:
        result = await asyncio.to_thread(service.cancel, run_id)
        report = await asyncio.to_thread(service.get_run, run_id)
    except RetrievalError:
        raise _unavailable() from None
    if result == "missing" or report is None:
        raise ApiError(ErrorCode.NOT_FOUND, DEFAULT_MESSAGES[ErrorCode.NOT_FOUND], 404)
    if result == "not_running":
        raise ApiError(ErrorCode.CONFLICT, "That run is not running, so it cannot be cancelled.", 409)
    return _run_out(report)


# --- evaluation runs (FR-EVAL-06, FR-EVAL-07, NFR-COST-03; UC-08) -------------------------------------


class EvalRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config_id: uuid.UUID
    test_set_version: str = Field(min_length=1, max_length=40)
    confirm_cost: bool = False


class EvalProgress(BaseModel):
    done: int
    total: int
    errors: int


class EvalRunOut(BaseModel):
    id: uuid.UUID
    config_id: uuid.UUID
    config_name: str
    test_set_version: str
    status: str
    progress: EvalProgress
    started_at: datetime.datetime
    duration_s: float | None = None
    cost_estimate_eur: float | None = None
    cost_eur: float | None = None
    git_commit: str | None = None
    prompt_versions: dict[str, str]
    model_names: dict[str, str]
    metrics: dict[str, Any] | None = None
    error: str | None = None


class ChangedQuestionOut(BaseModel):
    question_id: str
    question: str
    base_outcome: str
    other_outcome: str
    base_answer: str
    other_answer: str


class EvalComparisonOut(BaseModel):
    base: EvalRunOut
    other: EvalRunOut
    deltas: dict[str, float]
    changed_questions: list[ChangedQuestionOut]


def _eval_out(view: EvalRunView) -> EvalRunOut:
    r = view.run
    return EvalRunOut(
        id=r.id,
        config_id=r.config_id,
        config_name=r.config_name,
        test_set_version=r.test_set_version,
        status=r.status,
        progress=EvalProgress(done=r.done, total=max(view.total, r.done), errors=r.errors),
        started_at=r.started_at,
        duration_s=r.duration_s,
        cost_estimate_eur=r.cost_estimate_eur,
        cost_eur=r.cost_eur,
        git_commit=r.git_commit,
        prompt_versions={str(k): str(v) for k, v in r.prompt_versions.items()},
        model_names={str(k): str(v) for k, v in r.model_names.items()},
        metrics=r.metrics,
        error=r.error,
    )


def _comparison_out(c: Comparison) -> EvalComparisonOut:
    return EvalComparisonOut(
        base=_eval_out(c.base),
        other=_eval_out(c.other),
        deltas=c.deltas,
        changed_questions=[
            ChangedQuestionOut(**{name: getattr(q, name) for name in ChangedQuestionOut.model_fields})
            for q in c.changed_questions
        ],
    )


@router.get("/eval-runs", summary="Evaluation runs, newest first (FR-EVAL-07)")
async def list_eval_runs(request: Request, _: AdminUser = Depends(require_admin)) -> list[EvalRunOut]:  # noqa: B008
    try:
        views = await asyncio.to_thread(get_eval_service(request.app).list_runs)
    except RetrievalError:
        raise _unavailable() from None
    return [_eval_out(v) for v in views]


@router.post("/eval-runs", status_code=202, summary="Start an eval run; returns the cost estimate")
async def start_eval_run(
    body: EvalRunRequest,
    request: Request,
    _: AdminUser = Depends(require_admin),  # noqa: B008
) -> EvalRunOut:
    service = get_eval_service(request.app)
    try:
        view = await asyncio.to_thread(
            service.start, body.config_id, body.test_set_version, body.confirm_cost
        )
    except ConfigNotFoundError:
        raise ApiError(ErrorCode.NOT_FOUND, DEFAULT_MESSAGES[ErrorCode.NOT_FOUND], 404) from None
    except TestSetNotFoundError:
        raise ApiError(ErrorCode.NOT_FOUND, "That test-set version does not exist.", 404) from None
    except ConfigNotActiveError:
        raise ApiError(
            ErrorCode.CONFLICT, "Activate this config first: questions are answered with the active one.", 409
        ) from None
    except EvalRunInProgressError:
        raise ApiError(ErrorCode.RUN_IN_PROGRESS, DEFAULT_MESSAGES[ErrorCode.RUN_IN_PROGRESS], 409) from None
    except CostConfirmationRequiredError as exc:
        raise ApiError(
            ErrorCode.CONFLICT,
            f"The estimated cost is {exc.estimate_eur:.2f} EUR. Confirm to start.",
            409,
            details={"estimate_eur": exc.estimate_eur, "reason": "cost_confirmation_required"},
        ) from None
    except DuplicateRunError as exc:
        raise ApiError(
            ErrorCode.CONFLICT,
            "This config already ran on this test set. Confirm to run it again.",
            409,
            details={"existing_run_id": str(exc.existing_run_id), "reason": "duplicate_run"},
        ) from None
    except RetrievalError:
        raise _unavailable() from None
    return _eval_out(view)


@router.get("/eval-runs/{run_id}", summary="One run, or a comparison with compare_with (FR-EVAL-07)")
async def get_eval_run(
    run_id: uuid.UUID,
    request: Request,
    compare_with: uuid.UUID | None = None,
    _: AdminUser = Depends(require_admin),  # noqa: B008
) -> EvalRunOut | EvalComparisonOut:
    service = get_eval_service(request.app)
    try:
        if compare_with is not None:
            comparison = await asyncio.to_thread(service.compare, run_id, compare_with)
            if comparison is None:
                raise ApiError(ErrorCode.NOT_FOUND, DEFAULT_MESSAGES[ErrorCode.NOT_FOUND], 404)
            return _comparison_out(comparison)
        view = await asyncio.to_thread(service.get_run, run_id)
    except RetrievalError:
        raise _unavailable() from None
    if view is None:
        raise ApiError(ErrorCode.NOT_FOUND, DEFAULT_MESSAGES[ErrorCode.NOT_FOUND], 404)
    return _eval_out(view)
