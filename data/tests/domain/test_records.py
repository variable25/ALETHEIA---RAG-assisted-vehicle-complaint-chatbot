from collections.abc import Callable
from datetime import date, datetime
from typing import Any

import pytest
from aletheia_data.domain import (
    Complaint,
    ComponentRef,
    Recall,
    Record,
    RecordType,
    Vehicle,
    parse_record,
)
from pydantic import ValidationError

Kwargs = Callable[..., dict[str, Any]]


def test_FR_ING_02_recall_valid(recall_kwargs: Kwargs) -> None:
    recall = Recall(**recall_kwargs())
    assert recall.type is RecordType.RECALL
    assert recall.campaign_no == "23V456000"
    assert recall.id == "recall:23V456000"
    assert recall.text_for_chunking() == recall.body_text
    assert recall.vehicles[0].make == "TESLA"


def test_FR_ING_02_complaint_valid(complaint_kwargs: Kwargs) -> None:
    complaint = Complaint(**complaint_kwargs())
    assert complaint.type is RecordType.COMPLAINT
    assert complaint.odi_no == "11633472"
    assert complaint.id == "complaint:11633472"
    assert complaint.text_for_chunking() == complaint.narrative


def test_FR_ING_02_type_default_set_by_subclass(recall_kwargs: Kwargs, complaint_kwargs: Kwargs) -> None:
    data = recall_kwargs()
    del data["type"]
    assert Recall(**data).type is RecordType.RECALL
    data = complaint_kwargs()
    del data["type"]
    assert Complaint(**data).type is RecordType.COMPLAINT


def test_FR_ING_02_type_is_fixed_per_subclass(recall_kwargs: Kwargs, complaint_kwargs: Kwargs) -> None:
    with pytest.raises(ValidationError):
        Recall(**recall_kwargs(type="complaint"))
    with pytest.raises(ValidationError):
        Complaint(**complaint_kwargs(type="recall"))


def test_FR_ING_02_record_base_is_abstract(recall_kwargs: Kwargs) -> None:
    data = recall_kwargs()
    for key in (
        "report_date",
        "defect_summary",
        "consequence",
        "remedy",
        "manufacturer",
        "potentially_affected",
    ):
        del data[key]
    with pytest.raises(ValidationError, match="abstract"):
        Record(**data)


def test_FR_ING_02_complaint_id_matches_type(complaint_kwargs: Kwargs) -> None:
    with pytest.raises(ValidationError, match="does not match"):
        Complaint(**complaint_kwargs(id="recall:11633472"))
    with pytest.raises(ValidationError, match="does not match"):
        Complaint(**complaint_kwargs(id="complaint:99999999"))


def test_FR_ING_02_recall_id_matches_type(recall_kwargs: Kwargs) -> None:
    with pytest.raises(ValidationError, match="does not match"):
        Recall(**recall_kwargs(id="recall:23V000000"))
    with pytest.raises(ValidationError, match="does not match"):
        Recall(**recall_kwargs(id="complaint:23V456000"))


def test_FR_ING_02_source_id_format_validated(recall_kwargs: Kwargs, complaint_kwargs: Kwargs) -> None:
    with pytest.raises(ValidationError):
        Recall(**recall_kwargs(id="recall:BAD", source_id="BAD"))
    with pytest.raises(ValidationError):
        Complaint(**complaint_kwargs(id="complaint:12x", source_id="12x"))


def test_FR_ING_02_source_id_must_be_canonical_case(recall_kwargs: Kwargs) -> None:
    with pytest.raises(ValidationError):
        Recall(**recall_kwargs(id="recall:23v456000", source_id="23v456000"))


def test_FR_ING_02_recall_requires_report_date(recall_kwargs: Kwargs) -> None:
    data = recall_kwargs()
    del data["report_date"]
    with pytest.raises(ValidationError, match="report_date"):
        Recall(**data)


@pytest.mark.parametrize("value", ["", "   ", "\n"])
def test_FR_ING_02_recall_requires_defect_summary(recall_kwargs: Kwargs, value: str) -> None:
    with pytest.raises(ValidationError, match="defect_summary"):
        Recall(**recall_kwargs(defect_summary=value))
    data = recall_kwargs()
    del data["defect_summary"]
    with pytest.raises(ValidationError, match="defect_summary"):
        Recall(**data)


def test_FR_ING_02_recall_optional_text_fields_default_empty(recall_kwargs: Kwargs) -> None:
    data = recall_kwargs(potentially_affected=None)
    for key in ("consequence", "remedy", "manufacturer"):
        del data[key]
    recall = Recall(**data)
    assert (recall.consequence, recall.remedy, recall.manufacturer) == ("", "", "")
    assert recall.potentially_affected is None


def test_FR_ING_02_recall_potentially_affected_non_negative(recall_kwargs: Kwargs) -> None:
    assert Recall(**recall_kwargs(potentially_affected=0)).potentially_affected == 0
    with pytest.raises(ValidationError):
        Recall(**recall_kwargs(potentially_affected=-1))


@pytest.mark.parametrize("value", ["", "  \n "])
def test_FR_ING_02_complaint_requires_narrative(complaint_kwargs: Kwargs, value: str) -> None:
    with pytest.raises(ValidationError, match="narrative"):
        Complaint(**complaint_kwargs(narrative=value))
    data = complaint_kwargs()
    del data["narrative"]
    with pytest.raises(ValidationError, match="narrative"):
        Complaint(**data)


def test_FR_ING_02_complaint_requires_complaint_date(complaint_kwargs: Kwargs) -> None:
    data = complaint_kwargs()
    del data["complaint_date"]
    with pytest.raises(ValidationError, match="complaint_date"):
        Complaint(**data)


def test_FR_ING_02_complaint_incident_date_optional(complaint_kwargs: Kwargs) -> None:
    assert Complaint(**complaint_kwargs(incident_date=None)).incident_date is None


def test_FR_ING_02_complaint_injuries_and_deaths_non_negative(complaint_kwargs: Kwargs) -> None:
    with pytest.raises(ValidationError):
        Complaint(**complaint_kwargs(injuries=-1))
    with pytest.raises(ValidationError):
        Complaint(**complaint_kwargs(deaths=-1))
    complaint = Complaint(**complaint_kwargs(injuries=0, deaths=2))
    assert (complaint.injuries, complaint.deaths) == (0, 2)


def test_FR_ING_02_complaint_flags_and_counts_default(complaint_kwargs: Kwargs) -> None:
    data = complaint_kwargs()
    for key in ("crash", "fire", "injuries", "deaths"):
        del data[key]
    complaint = Complaint(**data)
    assert (complaint.crash, complaint.fire, complaint.injuries, complaint.deaths) == (False, False, 0, 0)


def test_FR_ING_02_record_requires_vehicle_and_component(recall_kwargs: Kwargs) -> None:
    with pytest.raises(ValidationError):
        Recall(**recall_kwargs(vehicles=[]))
    with pytest.raises(ValidationError):
        Recall(**recall_kwargs(components=[]))


def test_FR_ING_02_record_rejects_duplicate_vehicles(
    recall_kwargs: Kwargs, make_vehicle: Callable[..., Vehicle]
) -> None:
    with pytest.raises(ValidationError, match="duplicate vehicle"):
        Recall(**recall_kwargs(vehicles=[make_vehicle(), make_vehicle()]))
    ok = Recall(**recall_kwargs(vehicles=[make_vehicle(year=2021), make_vehicle(year=2022)]))
    assert len(ok.vehicles) == 2


def test_FR_ING_02_record_rejects_duplicate_component_raw(
    recall_kwargs: Kwargs, make_component: Callable[..., ComponentRef]
) -> None:
    with pytest.raises(ValidationError, match="duplicate component_raw"):
        Recall(**recall_kwargs(components=[make_component(), make_component()]))
    ok = Recall(
        **recall_kwargs(components=[make_component(), make_component("Brakes", "SERVICE BRAKES, AIR")])
    )
    assert len(ok.components) == 2


@pytest.mark.parametrize("value", ["", "abc", "A" * 64, "a" * 63, "a" * 65])
def test_FR_ING_05_content_hash_must_be_lowercase_sha256_hex(recall_kwargs: Kwargs, value: str) -> None:
    with pytest.raises(ValidationError, match="content_hash"):
        Recall(**recall_kwargs(content_hash=value))


def test_FR_ING_11_provenance_required(recall_kwargs: Kwargs) -> None:
    for key in ("source_file", "retrieved_at", "last_ingestion_run_id"):
        data = recall_kwargs()
        del data[key]
        with pytest.raises(ValidationError, match=key):
            Recall(**data)
    with pytest.raises(ValidationError, match="retrieved_at"):
        Recall(**recall_kwargs(retrieved_at=datetime(2026, 12, 1, 8, 30)))  # naive datetime


def test_FR_ING_06_body_text_stored_verbatim(complaint_kwargs: Kwargs) -> None:
    body = "  Leading space, trailing newline\n"
    complaint = Complaint(**complaint_kwargs(body_text=body))
    assert complaint.body_text == body
    assert complaint.text_for_chunking() == body


def test_FR_ING_06_body_text_must_not_be_blank(complaint_kwargs: Kwargs) -> None:
    with pytest.raises(ValidationError, match="body_text"):
        Complaint(**complaint_kwargs(body_text="  \n"))


def test_FR_ING_02_extra_fields_rejected(recall_kwargs: Kwargs) -> None:
    with pytest.raises(ValidationError):
        Recall(**recall_kwargs(unexpected="x"))


def test_FR_ING_02_records_are_frozen(recall_kwargs: Kwargs) -> None:
    recall = Recall(**recall_kwargs())
    with pytest.raises(ValidationError):
        recall.title = "other"  # type: ignore[misc]


def test_FR_UI_05_recall_nhtsa_url(recall_kwargs: Kwargs) -> None:
    assert Recall(**recall_kwargs()).nhtsa_url() == "https://www.nhtsa.gov/recalls?nhtsaId=23V456000"


def test_FR_UI_05_complaint_has_no_public_url(complaint_kwargs: Kwargs) -> None:
    assert Complaint(**complaint_kwargs()).nhtsa_url() is None


def test_FR_ING_02_parse_record_picks_class_by_type(recall_kwargs: Kwargs, complaint_kwargs: Kwargs) -> None:
    assert isinstance(parse_record(recall_kwargs()), Recall)
    assert isinstance(parse_record(complaint_kwargs()), Complaint)


def test_FR_ING_02_parse_record_rejects_unknown_type(recall_kwargs: Kwargs) -> None:
    with pytest.raises(ValidationError):
        parse_record(recall_kwargs(type="equipment"))
    data = recall_kwargs()
    del data["type"]
    with pytest.raises(ValidationError):
        parse_record(data)


def test_FR_ING_02_json_round_trip(recall_kwargs: Kwargs, complaint_kwargs: Kwargs) -> None:
    for original in (Recall(**recall_kwargs()), Complaint(**complaint_kwargs())):
        payload = original.model_dump(mode="json")
        assert payload["type"] == original.type.value
        assert isinstance(parse_record(payload), type(original))
        assert parse_record(payload) == original


def test_FR_ING_03_dates_serialise_iso_8601(recall_kwargs: Kwargs) -> None:
    payload = Recall(**recall_kwargs(report_date=date(2023, 8, 1))).model_dump(mode="json")
    assert payload["report_date"] == "2023-08-01"
    assert payload["retrieved_at"].startswith("2026-12-01T08:30:00")
