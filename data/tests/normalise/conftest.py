"""Helpers for the normalise / scope / record-building tests: fixture paths, builders, a default builder."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import UUID

import pytest
from aletheia_data.ingestion.build_records import Provenance, RecordBuilder
from aletheia_data.ingestion.normalise import Normaliser
from aletheia_data.ingestion.parse_common import ParsedVehicle
from aletheia_data.ingestion.parse_complaints import ParsedComplaint
from aletheia_data.ingestion.parse_recalls import ParsedRecall
from aletheia_data.ingestion.scope import DEFAULT_SCOPE, LoadScope, ScopeFilter

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
RUN_ID = UUID("00000000-0000-4000-8000-000000000001")
RETRIEVED_AT = datetime(2026, 12, 2, 9, 30, tzinfo=UTC)


@pytest.fixture
def complaints_fixture() -> Path:
    return FIXTURES / "complaints_sample.txt"


@pytest.fixture
def recalls_fixture() -> Path:
    return FIXTURES / "recalls_sample.txt"


@pytest.fixture
def normaliser() -> Normaliser:
    return Normaliser.from_reference()


@pytest.fixture
def provenance() -> Provenance:
    return Provenance(source_file="FIXTURE.zip", retrieved_at=RETRIEVED_AT, run_id=RUN_ID)


@pytest.fixture
def make_builder(normaliser: Normaliser) -> Callable[..., RecordBuilder]:
    """Build a RecordBuilder for a scope (default scope when omitted)."""

    def build(scope: LoadScope = DEFAULT_SCOPE, normaliser_: Normaliser | None = None) -> RecordBuilder:
        used = normaliser_ or normaliser
        return RecordBuilder(used, ScopeFilter(scope, aliases=used.aliases))

    return build


@pytest.fixture
def parsed_complaint() -> Callable[..., ParsedComplaint]:
    """A ParsedComplaint with sensible defaults; keyword arguments override fields."""

    def build(**overrides: object) -> ParsedComplaint:
        values: dict[str, object] = {
            "odi_number": "11000001",
            "vehicles": (ParsedVehicle("FORD", "F-150", 2021),),
            "components": ("ENGINE",),
            "narrative": "The engine stalled at 40 mph and would not restart.",
            "complaint_date": date(2021, 4, 5),
            "incident_date": date(2021, 3, 15),
            "crash": False,
            "fire": False,
            "injuries": 0,
            "deaths": 0,
            "first_row": 1,
            "row_count": 1,
        }
        values.update(overrides)
        return ParsedComplaint(**values)  # type: ignore[arg-type]

    return build


@pytest.fixture
def parsed_recall() -> Callable[..., ParsedRecall]:
    """A ParsedRecall with sensible defaults; keyword arguments override fields."""

    def build(**overrides: object) -> ParsedRecall:
        values: dict[str, object] = {
            "campaign_number": "23V456000",
            "vehicles": (ParsedVehicle("TESLA", "MODEL 3", 2022),),
            "components": ("ELECTRICAL SYSTEM:SOFTWARE",),
            "manufacturer": "Example Motor Co",
            "report_date": date(2023, 6, 15),
            "potentially_affected": 1200,
            "defect_summary": "A software error may cause the controller to restart.",
            "consequence": "The vehicle may stall.",
            "remedy": "Dealers will update the software.",
            "first_row": 1,
            "row_count": 1,
        }
        values.update(overrides)
        return ParsedRecall(**values)  # type: ignore[arg-type]

    return build
