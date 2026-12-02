"""Builders for valid domain objects; tests override single fields to provoke one failure at a time."""

from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID

import pytest
from aletheia_data.domain import ComponentRef, Vehicle, make_content_hash

RUN_ID = UUID("00000000-0000-4000-8000-000000000001")
CHUNK_ID = UUID("00000000-0000-4000-8000-0000000000c1")
RETRIEVED_AT = datetime(2026, 12, 1, 8, 30, tzinfo=UTC)


def vehicle(make: str = "TESLA", model: str = "MODEL 3", year: int = 2022) -> Vehicle:
    """Build a valid vehicle; display values are title-cased."""
    return Vehicle(
        make=make,
        make_display=make.title(),
        model=model,
        model_display=model.title(),
        model_year=year,
    )


def component(name: str = "Brakes", raw: str = "SERVICE BRAKES, HYDRAULIC") -> ComponentRef:
    return ComponentRef(component=name, component_raw=raw)


@pytest.fixture
def make_vehicle() -> Callable[..., Vehicle]:
    return vehicle


@pytest.fixture
def make_component() -> Callable[..., ComponentRef]:
    return component


@pytest.fixture
def recall_kwargs() -> Callable[..., dict[str, Any]]:
    def build(**overrides: Any) -> dict[str, Any]:
        body = "Brake line may leak.\nLoss of braking.\nDealers replace the line."
        data: dict[str, Any] = {
            "id": "recall:23V456000",
            "type": "recall",
            "source_id": "23V456000",
            "title": "Brake line leak",
            "vehicle_summary": "Tesla Model 3 · 2022",
            "vehicles": [vehicle()],
            "components": [component()],
            "body_text": body,
            "content_hash": make_content_hash(body, "23V456000"),
            "source_file": "FLAT_RCL_POST_2010.zip",
            "retrieved_at": RETRIEVED_AT,
            "last_ingestion_run_id": RUN_ID,
            "report_date": date(2023, 8, 1),
            "defect_summary": "Brake line may leak.",
            "consequence": "Loss of braking.",
            "remedy": "Dealers replace the line.",
            "manufacturer": "Tesla, Inc.",
            "potentially_affected": 1200,
        }
        data.update(overrides)
        return data

    return build


@pytest.fixture
def complaint_kwargs() -> Callable[..., dict[str, Any]]:
    def build(**overrides: Any) -> dict[str, Any]:
        body = "The brakes failed on the highway."
        data: dict[str, Any] = {
            "id": "complaint:11633472",
            "type": "complaint",
            "source_id": "11633472",
            "title": "Brakes failed",
            "vehicle_summary": "Tesla Model 3 · 2022",
            "vehicles": [vehicle()],
            "components": [component()],
            "body_text": body,
            "content_hash": make_content_hash(body, "11633472"),
            "source_file": "COMPLAINTS_RECEIVED_2020-2024.zip",
            "retrieved_at": RETRIEVED_AT,
            "last_ingestion_run_id": RUN_ID,
            "incident_date": date(2022, 5, 3),
            "complaint_date": date(2022, 5, 20),
            "narrative": body,
            "crash": True,
            "fire": False,
            "injuries": 1,
            "deaths": 0,
        }
        data.update(overrides)
        return data

    return build
