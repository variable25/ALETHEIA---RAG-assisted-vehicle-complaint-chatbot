"""``Record`` and ``FilterOptions`` payloads (contracts/openapi.yaml)."""

from __future__ import annotations

import datetime
import uuid
from typing import Literal

from pydantic import BaseModel


class Vehicle(BaseModel):
    make: str
    model: str
    model_year: int


class ComponentOut(BaseModel):
    component: str
    component_raw: str


class RecallFields(BaseModel):
    report_date: datetime.date | None = None
    manufacturer: str | None = None
    defect_summary: str | None = None
    consequence: str | None = None
    remedy: str | None = None
    potentially_affected: int | None = None


class ComplaintFields(BaseModel):
    incident_date: datetime.date | None = None
    complaint_date: datetime.date | None = None
    narrative: str | None = None
    crash: bool | None = None
    fire: bool | None = None
    injuries: int | None = None
    deaths: int | None = None


class Provenance(BaseModel):
    source: Literal["NHTSA"] = "NHTSA"
    source_file: str
    retrieved_at: datetime.datetime
    ingestion_run_id: uuid.UUID | None = None


class RecordOut(BaseModel):
    id: str
    type: Literal["recall", "complaint"]
    source_id: str
    title: str
    vehicle_summary: str
    vehicles: list[Vehicle]
    components: list[ComponentOut]
    body_text: str
    recall: RecallFields | None = None
    complaint: ComplaintFields | None = None
    nhtsa_url: str | None = None
    provenance: Provenance


class FilterOption(BaseModel):
    value: str
    label: str
    count: int


class Coverage(BaseModel):
    text: str
    last_loaded_at: datetime.datetime | None = None


class FilterOptions(BaseModel):
    makes: list[FilterOption]
    models: list[FilterOption] | None = None
    years: list[FilterOption]
    components: list[FilterOption]
    coverage: Coverage
