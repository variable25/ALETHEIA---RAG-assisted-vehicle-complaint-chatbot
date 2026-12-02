"""Tests for building domain records: titles, summary, body text, hash, scope, unmapped report
(FR-ING-03, FR-ING-04, FR-ING-11, FR-ING-05 groundwork)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from uuid import UUID

import pytest
from aletheia_data.domain import Complaint, Recall, make_content_hash, parse_record
from aletheia_data.ingestion import build_records
from aletheia_data.ingestion.build_records import (
    TITLE_MAX_LENGTH,
    Provenance,
    RecordBuilder,
    reported_line,
)
from aletheia_data.ingestion.normalise import DISPLAY_RULES_VERSION, Normaliser
from aletheia_data.ingestion.parse_common import ParsedVehicle
from aletheia_data.ingestion.parse_complaints import ParsedComplaint, parse_complaints
from aletheia_data.ingestion.parse_recalls import ParsedRecall, parse_recalls
from aletheia_data.ingestion.scope import LoadScope, ScopeFilter
from aletheia_data.reference import (
    TAXONOMY_FILENAME,
    MakeAliases,
    load_component_taxonomy,
    load_make_aliases,
    reference_dir,
)

EN_DASH = chr(0x2013)
ComplaintFactory = Callable[..., ParsedComplaint]
RecallFactory = Callable[..., ParsedRecall]
BuilderFactory = Callable[..., RecordBuilder]

# ---------------------------------------------------------------- recall record


def test_FR_ING_03_recall_record_has_normalised_vehicles_and_components(
    make_builder: BuilderFactory, parsed_recall: RecallFactory, provenance: Provenance
) -> None:
    parsed = parsed_recall(
        vehicles=(
            ParsedVehicle("Tesla", "Model Y", 2022),
            ParsedVehicle("TESLA", "MODEL 3", 2022),
            ParsedVehicle("TESLA", "MODEL 3", 2019),
        ),
        components=("STRUCTURE:BODY", "ELECTRICAL SYSTEM:SOFTWARE"),
    )
    recall = make_builder().build_recall(parsed, provenance)
    assert isinstance(recall, Recall)
    assert recall.id == "recall:23V456000"
    assert [(v.make, v.model, v.model_year) for v in recall.vehicles] == [
        ("TESLA", "MODEL 3", 2019),
        ("TESLA", "MODEL 3", 2022),
        ("TESLA", "MODEL Y", 2022),
    ]
    assert [(c.component, c.component_raw) for c in recall.components] == [
        ("Electrical system", "ELECTRICAL SYSTEM:SOFTWARE"),
        ("Structure & body", "STRUCTURE:BODY"),
    ]
    assert recall.report_date.isoformat() == "2023-06-15"


def test_FR_ING_11_records_carry_provenance(
    make_builder: BuilderFactory,
    parsed_recall: RecallFactory,
    parsed_complaint: ComplaintFactory,
    provenance: Provenance,
) -> None:
    builder = make_builder()
    recall = builder.build_recall(parsed_recall(), provenance)
    complaint = builder.build_complaint(parsed_complaint(), provenance)
    assert recall is not None
    assert complaint is not None
    for record in (recall, complaint):
        assert record.source_file == "FIXTURE.zip"
        assert record.retrieved_at == provenance.retrieved_at
        assert record.last_ingestion_run_id == UUID("00000000-0000-4000-8000-000000000001")


def test_FR_ING_03_recall_vehicle_summary_and_title_formats(
    make_builder: BuilderFactory, parsed_recall: RecallFactory, provenance: Provenance
) -> None:
    builder = make_builder()
    single = builder.build_recall(parsed_recall(), provenance)
    assert single is not None
    assert single.vehicle_summary == "Tesla Model 3 · 2022"
    assert single.title == "Recall 23V456000: Electrical System"

    several = builder.build_recall(
        parsed_recall(
            vehicles=(
                ParsedVehicle("TESLA", "MODEL 3", 2019),
                ParsedVehicle("TESLA", "MODEL Y", 2022),
                ParsedVehicle("TESLA", "MODEL 3", 2022),
            ),
            components=("ELECTRICAL SYSTEM:SOFTWARE", "STRUCTURE:BODY", "AIR BAGS", "ENGINE"),
        ),
        provenance,
    )
    assert several is not None
    assert several.vehicle_summary == f"Tesla Model 3, Model Y · 2019{EN_DASH}2022"
    assert several.title == "Recall 23V456000: Air Bags, Electrical System +2 more"


def test_FR_ING_03_recall_body_text_is_a_labelled_template(
    make_builder: BuilderFactory, parsed_recall: RecallFactory, provenance: Provenance
) -> None:
    recall = make_builder().build_recall(parsed_recall(), provenance)
    assert recall is not None
    assert recall.body_text == (
        "Recall 23V456000: Electrical System\n"
        "Vehicles: Tesla Model 3 · 2022\n"
        "Components: ELECTRICAL SYSTEM:SOFTWARE\n"
        "Defect: A software error may cause the controller to restart.\n"
        "Consequence: The vehicle may stall.\n"
        "Remedy: Dealers will update the software."
    )
    assert recall.text_for_chunking() == recall.body_text


def test_FR_ING_03_recall_body_text_omits_empty_sections(
    make_builder: BuilderFactory, parsed_recall: RecallFactory, provenance: Provenance
) -> None:
    recall = make_builder().build_recall(parsed_recall(consequence="", remedy=""), provenance)
    assert recall is not None
    assert "Consequence:" not in recall.body_text
    assert "Remedy:" not in recall.body_text
    assert recall.body_text.endswith("restart.")


# ---------------------------------------------------------------- complaint record


def test_FR_ING_03_complaint_record_fields_title_and_body(
    make_builder: BuilderFactory, parsed_complaint: ComplaintFactory, provenance: Provenance
) -> None:
    parsed = parsed_complaint(
        components=("POWER TRAIN", "ENGINE"),
        crash=True,
        fire=True,
        injuries=2,
        deaths=1,
    )
    complaint = make_builder().build_complaint(parsed, provenance)
    assert isinstance(complaint, Complaint)
    assert complaint.id == "complaint:11000001"
    assert complaint.vehicle_summary == "Ford F-150 · 2021"
    assert complaint.title == "Ford F-150 2021: Engine, Power Train"
    assert complaint.body_text == (
        "Ford F-150 2021: Engine, Power Train\n"
        "Vehicles: Ford F-150 · 2021\n"
        "Components: ENGINE; POWER TRAIN\n"
        "Reported: crash; fire; 2 injuries; 1 death\n"
        "Narrative: The engine stalled at 40 mph and would not restart."
    )
    assert complaint.narrative == "The engine stalled at 40 mph and would not restart."
    assert (complaint.crash, complaint.fire, complaint.injuries, complaint.deaths) == (True, True, 2, 1)
    assert complaint.complaint_date.isoformat() == "2021-04-05"
    assert complaint.incident_date is not None


def test_FR_ING_03_complaint_narrative_is_kept_verbatim_inside_the_body(
    make_builder: BuilderFactory, parsed_complaint: ComplaintFactory, provenance: Provenance
) -> None:
    narrative = "Brakes \"failed\" & the 'ABS' light came on; Straße 100 % wet. Next sentence."
    complaint = make_builder().build_complaint(parsed_complaint(narrative=narrative), provenance)
    assert complaint is not None
    assert complaint.body_text.endswith(f"Narrative: {narrative}")
    assert complaint.body_text.count(narrative) == 1


def test_FR_ING_03_reported_line_only_lists_what_is_reported() -> None:
    assert reported_line(False, False, 0, 0) is None
    assert reported_line(True, False, 0, 0) == "crash"
    assert reported_line(False, True, 1, 0) == "fire; 1 injury"
    assert reported_line(False, False, 0, 3) == "3 deaths"


def test_FR_ING_03_complaint_with_several_vehicles_uses_the_summary_in_the_title(
    make_builder: BuilderFactory, parsed_complaint: ComplaintFactory, provenance: Provenance
) -> None:
    parsed = parsed_complaint(
        vehicles=(ParsedVehicle("FORD", "RANGER", 2020), ParsedVehicle("FORD", "F-150", 2020)),
    )
    complaint = make_builder().build_complaint(parsed, provenance)
    assert complaint is not None
    assert complaint.vehicle_summary == "Ford F-150, Ranger · 2020"
    assert complaint.title == "Ford F-150, Ranger · 2020: Engine"


def test_FR_ING_03_title_is_cut_at_the_length_limit(
    make_builder: BuilderFactory, parsed_complaint: ComplaintFactory, provenance: Provenance
) -> None:
    long_raw = "ENGINE " + "VERY LONG PART NAME " * 12
    parsed = parsed_complaint(components=(long_raw.strip(),))
    complaint = make_builder().build_complaint(parsed, provenance)
    assert complaint is not None
    assert TITLE_MAX_LENGTH - 2 <= len(complaint.title) <= TITLE_MAX_LENGTH
    assert complaint.title.endswith("…")


# ---------------------------------------------------------------- FR-ING-03 criterion 1 and 2


def test_FR_ING_03_ford_and_Ford_records_share_one_make(
    make_builder: BuilderFactory, parsed_complaint: ComplaintFactory, provenance: Provenance
) -> None:
    builder = make_builder()
    first = builder.build_complaint(
        parsed_complaint(vehicles=(ParsedVehicle("FORD", "F-150", 2021),)), provenance
    )
    second = builder.build_complaint(
        parsed_complaint(odi_number="11000002", vehicles=(ParsedVehicle("Ford", "f-150", 2021),)),
        provenance,
    )
    assert first is not None
    assert second is not None
    assert {v.make for v in first.vehicles + second.vehicles} == {"FORD"}
    assert {v.make_display for v in first.vehicles + second.vehicles} == {"Ford"}


def test_FR_ING_03_unmapped_component_is_other_and_listed_with_counts(
    make_builder: BuilderFactory, parsed_complaint: ComplaintFactory, provenance: Provenance
) -> None:
    builder = make_builder()
    parsed = [
        parsed_complaint(odi_number="1", components=("ENGINE", "FLUX CAPACITOR:MAIN")),
        parsed_complaint(odi_number="2", components=("FLUX CAPACITOR:MAIN",)),
        parsed_complaint(odi_number="3", components=("WARP DRIVE", "FLUX CAPACITOR:MAIN")),
        parsed_complaint(odi_number="4", components=("UNKNOWN OR OTHER",)),
    ]
    records = list(builder.complaints(parsed, provenance))
    first = records[0]
    assert {c.component_raw: c.component for c in first.components} == {
        "ENGINE": "Engine & cooling",
        "FLUX CAPACITOR:MAIN": "Other",
    }
    assert builder.stats.unmapped_report() == [("FLUX CAPACITOR:MAIN", 3), ("WARP DRIVE", 1)]
    # An explicit "Other" rule is a mapped value and is not reported.
    assert "UNKNOWN OR OTHER" not in builder.stats.unmapped_components


def test_FR_ING_03_unmapped_strings_of_out_of_scope_records_are_not_reported(
    make_builder: BuilderFactory, parsed_complaint: ComplaintFactory, provenance: Provenance
) -> None:
    builder = make_builder()
    parsed = parsed_complaint(
        vehicles=(ParsedVehicle("WINNEBAGO", "VIEW", 2021),), components=("WARP DRIVE",)
    )
    assert builder.build_complaint(parsed, provenance) is None
    assert builder.stats.unmapped_components == {}


# ---------------------------------------------------------------- FR-ING-03 criterion 3: mapping change


def test_FR_ING_03_taxonomy_change_does_not_change_body_text_or_content_hash(
    tmp_path: Path,
    normaliser: Normaliser,
    parsed_recall: RecallFactory,
    parsed_complaint: ComplaintFactory,
    provenance: Provenance,
) -> None:
    raw_doc = json.loads((reference_dir() / TAXONOMY_FILENAME).read_text(encoding="utf-8"))
    for rule in raw_doc["rules"]:
        if rule["prefix"] == "ELECTRICAL SYSTEM":
            rule["value"] = "Other"  # the mapping changed
        if rule["prefix"] == "ENGINE":
            rule["value"] = "Powertrain & transmission"
    raw_doc["version"] = "changed"
    changed_path = tmp_path / "taxonomy.json"
    changed_path.write_text(json.dumps(raw_doc), encoding="utf-8")
    changed = Normaliser(normaliser.aliases, load_component_taxonomy(changed_path))

    recall_parsed = parsed_recall(components=("ELECTRICAL SYSTEM:SOFTWARE",))
    complaint_parsed = parsed_complaint(components=("ENGINE",))
    for build in ("build_recall", "build_complaint"):
        parsed = recall_parsed if build == "build_recall" else complaint_parsed
        before = getattr(RecordBuilder(normaliser, ScopeFilter()), build)(parsed, provenance)
        after = getattr(RecordBuilder(changed, ScopeFilter()), build)(parsed, provenance)
        assert before.body_text == after.body_text
        assert before.content_hash == after.content_hash
        assert before.title == after.title
        assert [c.component for c in before.components] != [c.component for c in after.components]
        assert [c.component_raw for c in before.components] == [c.component_raw for c in after.components]


# ---------------------------------------------------------------- scope at record level


def test_FR_ING_04_record_keeps_only_in_scope_vehicles(
    make_builder: BuilderFactory, parsed_recall: RecallFactory, provenance: Provenance
) -> None:
    builder = make_builder()
    parsed = parsed_recall(
        vehicles=(
            ParsedVehicle("TESLA", "MODEL 3", 2018),
            ParsedVehicle("TESLA", "MODEL 3", 2022),
            ParsedVehicle("THOR MOTOR COACH", "AXIS", 2022),
            ParsedVehicle("TESLA", "MODEL Y", 2026),
        )
    )
    recall = builder.build_recall(parsed, provenance)
    assert recall is not None
    assert [(v.make, v.model, v.model_year) for v in recall.vehicles] == [("TESLA", "MODEL 3", 2022)]
    assert recall.vehicle_summary == "Tesla Model 3 · 2022"
    assert "Model Y" not in recall.body_text
    assert (builder.stats.records_built, builder.stats.vehicles_dropped) == (1, 3)


def test_FR_ING_04_record_without_in_scope_vehicle_is_dropped_and_counted(
    make_builder: BuilderFactory,
    parsed_recall: RecallFactory,
    parsed_complaint: ComplaintFactory,
    provenance: Provenance,
) -> None:
    builder = make_builder()
    assert (
        builder.build_recall(parsed_recall(vehicles=(ParsedVehicle("TESLA", "MODEL 3", 2018),)), provenance)
        is None
    )
    assert (
        builder.build_complaint(
            parsed_complaint(vehicles=(ParsedVehicle("HARLEY-DAVIDSON", "FLH", 2022),)), provenance
        )
        is None
    )
    kept = builder.build_complaint(parsed_complaint(), provenance)
    assert kept is not None
    stats = builder.stats
    assert (stats.records_in, stats.records_built, stats.records_out_of_scope) == (3, 1, 2)
    assert stats.balanced()


def test_FR_ING_04_explicit_scope_excludes_every_record_outside_it(
    make_builder: BuilderFactory, parsed_complaint: ComplaintFactory, provenance: Provenance
) -> None:
    scope = LoadScope(makes=["Ford", "Tesla"], year_from=2020, year_to=2022)
    builder = make_builder(scope)
    parsed = [
        parsed_complaint(odi_number="1", vehicles=(ParsedVehicle("FORD", "F-150", 2021),)),
        parsed_complaint(odi_number="2", vehicles=(ParsedVehicle("TESLA", "MODEL 3", 2022),)),
        parsed_complaint(odi_number="3", vehicles=(ParsedVehicle("TOYOTA", "CAMRY", 2021),)),
        parsed_complaint(odi_number="4", vehicles=(ParsedVehicle("FORD", "F-150", 2023),)),
        parsed_complaint(odi_number="5", vehicles=(ParsedVehicle("FORD", "F-150", 2019),)),
    ]
    records = list(builder.complaints(parsed, provenance))
    assert [r.source_id for r in records] == ["1", "2"]
    for record in records:
        for vehicle in record.vehicles:
            assert vehicle.make in {"FORD", "TESLA"}
            assert 2020 <= vehicle.model_year <= 2022


def test_FR_ING_04_alias_folded_duplicate_vehicles_collapse_into_one(
    make_builder: BuilderFactory, parsed_complaint: ComplaintFactory, provenance: Provenance
) -> None:
    parsed = parsed_complaint(
        vehicles=(
            ParsedVehicle("MERCEDES-BENZ", "GLC 300", 2021),
            ParsedVehicle("MERCEDES BENZ", "GLC 300", 2021),
        )
    )
    complaint = make_builder().build_complaint(parsed, provenance)
    assert complaint is not None
    assert len(complaint.vehicles) == 1
    assert complaint.vehicles[0].make == "MERCEDES-BENZ"


# ---------------------------------------------------------------- content hash and determinism


def test_FR_ING_05_content_hash_is_sha256_hex_and_matches_the_domain_helper(
    make_builder: BuilderFactory, parsed_complaint: ComplaintFactory, provenance: Provenance
) -> None:
    complaint = make_builder().build_complaint(parsed_complaint(), provenance)
    assert complaint is not None
    assert len(complaint.content_hash) == 64
    expected = make_content_hash(
        complaint.body_text,
        f"complaint-v1.{DISPLAY_RULES_VERSION}",
        "11000001",
        "2021-04-05",
        "2021-03-15",
        False,
        False,
        0,
        0,
        "FORD|F-150|2021",
        "ENGINE",
    )
    assert complaint.content_hash == expected


def test_FR_ING_05_display_rules_version_is_part_of_the_hash_tag() -> None:
    """A display-rule change must be a visible re-embed. The tags are pinned here, so editing the display
    rules (and bumping ``DISPLAY_RULES_VERSION``) means changing this test on purpose."""
    assert DISPLAY_RULES_VERSION == "d1"
    assert build_records._RECALL_HASH_TAG == "recall-v1.d1"
    assert build_records._COMPLAINT_HASH_TAG == "complaint-v1.d1"


def test_FR_ING_05_same_input_gives_same_records_and_hashes(
    make_builder: BuilderFactory,
    parsed_complaint: ComplaintFactory,
    parsed_recall: RecallFactory,
    provenance: Provenance,
) -> None:
    complaints = [parsed_complaint(odi_number=str(i), narrative=f"Narrative {i}.") for i in range(1, 6)]
    recalls = [parsed_recall(campaign_number=f"23V45{i}000") for i in range(5)]
    first = (
        list(make_builder().complaints(complaints, provenance)),
        list(make_builder().recalls(recalls, provenance)),
    )
    second = (
        list(make_builder().complaints(complaints, provenance)),
        list(make_builder().recalls(recalls, provenance)),
    )
    assert first == second
    assert len({r.content_hash for r in first[0]}) == 5


def test_FR_ING_05_row_order_inside_a_record_does_not_change_text_or_hash(
    make_builder: BuilderFactory, parsed_recall: RecallFactory, provenance: Provenance
) -> None:
    vehicles = (ParsedVehicle("TESLA", "MODEL Y", 2022), ParsedVehicle("TESLA", "MODEL 3", 2021))
    components = ("STRUCTURE:BODY", "ELECTRICAL SYSTEM:SOFTWARE")
    forward = make_builder().build_recall(parsed_recall(vehicles=vehicles, components=components), provenance)
    backward = make_builder().build_recall(
        parsed_recall(vehicles=vehicles[::-1], components=components[::-1]), provenance
    )
    assert forward is not None
    assert backward is not None
    assert forward == backward


@pytest.mark.parametrize(
    "change",
    [
        {"narrative": "The engine stalled again."},
        {"complaint_date": date(2021, 4, 6)},
        {"incident_date": None},
        {"crash": True},
        {"fire": True},
        {"injuries": 1},
        {"deaths": 1},
        {"components": ("STEERING",)},
        {"vehicles": (ParsedVehicle("FORD", "F-150", 2022),)},
    ],
)
def test_FR_ING_05_any_change_to_a_stored_complaint_value_changes_the_hash(
    change: dict[str, object],
    make_builder: BuilderFactory,
    parsed_complaint: ComplaintFactory,
    provenance: Provenance,
) -> None:
    base = make_builder().build_complaint(parsed_complaint(), provenance)
    changed = make_builder().build_complaint(parsed_complaint(**change), provenance)
    assert base is not None
    assert changed is not None
    assert base.content_hash != changed.content_hash


@pytest.mark.parametrize(
    "change",
    [
        {"defect_summary": "A different defect."},
        {"consequence": ""},
        {"remedy": "Replace the module."},
        {"manufacturer": "Other Motor Co"},
        {"potentially_affected": 1201},
        {"potentially_affected": None},
        {"report_date": date(2023, 6, 16)},
        {"components": ("STRUCTURE:BODY",)},
    ],
)
def test_FR_ING_05_any_change_to_a_stored_recall_value_changes_the_hash(
    change: dict[str, object],
    make_builder: BuilderFactory,
    parsed_recall: RecallFactory,
    provenance: Provenance,
) -> None:
    base = make_builder().build_recall(parsed_recall(), provenance)
    changed = make_builder().build_recall(parsed_recall(**change), provenance)
    assert base is not None
    assert changed is not None
    assert base.content_hash != changed.content_hash


def test_FR_ING_05_provenance_is_not_part_of_the_hash(
    make_builder: BuilderFactory, parsed_recall: RecallFactory, provenance: Provenance
) -> None:
    other = Provenance(
        source_file="OTHER.zip",
        retrieved_at=provenance.retrieved_at.replace(day=3),
        run_id=UUID("00000000-0000-4000-8000-000000000002"),
    )
    first = make_builder().build_recall(parsed_recall(), provenance)
    second = make_builder().build_recall(parsed_recall(), other)
    assert first is not None
    assert second is not None
    assert first.content_hash == second.content_hash
    assert first.last_ingestion_run_id != second.last_ingestion_run_id


# ---------------------------------------------------------------- PII hook


def test_NFR_PRIV_03_scrub_hook_runs_before_body_text_and_hash_are_built(
    normaliser: Normaliser,
    parsed_complaint: ComplaintFactory,
    parsed_recall: RecallFactory,
    provenance: Provenance,
) -> None:
    def scrub(text: str) -> str:
        return text.replace("john@example.com", "[removed]").replace("555-1234", "[removed]")

    builder = RecordBuilder(normaliser, ScopeFilter(), scrub=scrub)
    complaint = builder.build_complaint(
        parsed_complaint(narrative="Mail john@example.com or call 555-1234 about it."), provenance
    )
    recall = builder.build_recall(parsed_recall(remedy="Call 555-1234 for help."), provenance)
    assert complaint is not None
    assert recall is not None
    assert complaint.narrative == "Mail [removed] or call [removed] about it."
    assert "john@example.com" not in complaint.body_text
    assert "555-1234" not in complaint.body_text
    assert "555-1234" not in recall.body_text
    assert recall.remedy == "Call [removed] for help."
    plain = RecordBuilder(normaliser, ScopeFilter(), scrub=lambda text: text).build_complaint(
        parsed_complaint(narrative="Mail john@example.com or call 555-1234 about it."), provenance
    )
    assert plain is not None
    assert plain.content_hash != complaint.content_hash


def test_NFR_PRIV_03_default_scrubber_removes_pii_and_counts_it(
    make_builder: BuilderFactory,
    parsed_complaint: ComplaintFactory,
    parsed_recall: RecallFactory,
    provenance: Provenance,
) -> None:
    builder = make_builder()
    complaint = builder.build_complaint(
        parsed_complaint(narrative="Mail jo@example.com or call (555) 234-5678."), provenance
    )
    recall = builder.build_recall(parsed_recall(remedy="Phone: 800-555-0199."), provenance)
    assert complaint is not None
    assert recall is not None
    assert complaint.narrative == "Mail [removed] or call [removed]."
    assert "[removed]" in recall.remedy
    assert "example.com" not in complaint.body_text
    assert builder.stats.pii_replacements == 3


# ---------------------------------------------------------------- end to end over the fixture files


def _build_from_fixtures(
    complaints_fixture: Path,
    recalls_fixture: Path,
    normaliser: Normaliser,
    scope: LoadScope,
    provenance: Provenance,
) -> tuple[list[Complaint], list[Recall], RecordBuilder, ScopeFilter]:
    scope_filter = ScopeFilter(scope, aliases=normaliser.aliases)
    builder = RecordBuilder(normaliser, scope_filter)
    complaints = list(
        builder.complaints(
            parse_complaints(complaints_fixture, row_filter=scope_filter.row_filter), provenance
        )
    )
    recalls = list(
        builder.recalls(parse_recalls(recalls_fixture, row_filter=scope_filter.row_filter), provenance)
    )
    return complaints, recalls, builder, scope_filter


def test_FR_ING_04_end_to_end_fixtures_parse_normalise_scope_and_validate(
    complaints_fixture: Path, recalls_fixture: Path, normaliser: Normaliser, provenance: Provenance
) -> None:
    complaints, recalls, builder, scope_filter = _build_from_fixtures(
        complaints_fixture, recalls_fixture, normaliser, LoadScope(), provenance
    )
    assert complaints
    assert recalls
    for record in [*complaints, *recalls]:
        assert parse_record(record.model_dump(mode="json")) == record
        assert all(2019 <= v.model_year <= 2025 for v in record.vehicles)
        assert record.vehicle_summary
        assert record.body_text.startswith(record.title)
    by_id = {r.id: r for r in complaints}
    split = by_id["complaint:11000001"]
    assert {c.component_raw for c in split.components} == {"ENGINE", "ELECTRICAL SYSTEM", "POWER TRAIN"}
    two_vehicles = by_id["complaint:11000012"]
    assert [(v.make, v.model) for v in two_vehicles.vehicles] == [("FORD", "F-150"), ("FORD", "RANGER")]
    campaign = {r.id: r for r in recalls}["recall:23V456000"]
    assert campaign.vehicle_summary == f"Tesla Model 3, Model X, Model Y · 2021{EN_DASH}2023"
    stats = builder.stats
    assert stats.balanced()
    assert stats.records_built == len(complaints) + len(recalls)
    assert scope_filter.counts.rows_checked > 0


def test_FR_ING_05_loading_the_same_files_twice_gives_identical_records(
    complaints_fixture: Path, recalls_fixture: Path, normaliser: Normaliser, provenance: Provenance
) -> None:
    first = _build_from_fixtures(complaints_fixture, recalls_fixture, normaliser, LoadScope(), provenance)
    second = _build_from_fixtures(complaints_fixture, recalls_fixture, normaliser, LoadScope(), provenance)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert [r.content_hash for r in first[0]] == [r.content_hash for r in second[0]]


def test_FR_ING_04_end_to_end_narrow_scope_leaves_no_record_outside_it(
    complaints_fixture: Path, recalls_fixture: Path, normaliser: Normaliser, provenance: Provenance
) -> None:
    scope = LoadScope(makes=["Ford", "Tesla"], year_from=2020, year_to=2022)
    complaints, recalls, builder, _ = _build_from_fixtures(
        complaints_fixture, recalls_fixture, normaliser, scope, provenance
    )
    assert complaints
    assert recalls
    for record in [*complaints, *recalls]:
        assert {v.make for v in record.vehicles} <= {"FORD", "TESLA"}
        assert all(2020 <= v.model_year <= 2022 for v in record.vehicles)
    assert builder.stats.balanced()


def test_FR_ING_04_post_parse_filtering_matches_parse_time_filtering_for_vehicles(
    complaints_fixture: Path, normaliser: Normaliser, provenance: Provenance
) -> None:
    scope = LoadScope(makes=["Ford"], year_from=2020, year_to=2022)
    scope_filter = ScopeFilter(scope, aliases=normaliser.aliases)
    at_parse = RecordBuilder(normaliser, scope_filter)
    early = list(
        at_parse.complaints(
            parse_complaints(complaints_fixture, row_filter=scope_filter.row_filter), provenance
        )
    )
    late_builder = RecordBuilder(normaliser, ScopeFilter(scope, aliases=normaliser.aliases))
    late = list(late_builder.complaints(parse_complaints(complaints_fixture), provenance))
    assert [(r.id, r.vehicles) for r in early] == [(r.id, r.vehicles) for r in late]


def test_FR_ING_03_aliases_object_is_shared_with_the_scope_filter(normaliser: Normaliser) -> None:
    aliases: MakeAliases = load_make_aliases()
    assert ScopeFilter(aliases=aliases).is_in_scope("MERCEDES BENZ", 2021)
    assert normaliser.canonical_make("MERCEDES BENZ") == "MERCEDES-BENZ"


# ---------------------------------------------------------------- invalid records


def test_FR_ING_02_record_that_fails_domain_validation_is_rejected_and_counted(
    normaliser: Normaliser,
    parsed_complaint: ComplaintFactory,
    parsed_recall: RecallFactory,
    provenance: Provenance,
) -> None:
    builder = RecordBuilder(normaliser, ScopeFilter(), scrub=lambda _text: "")
    assert builder.build_complaint(parsed_complaint(first_row=7), provenance) is None
    assert builder.build_recall(parsed_recall(first_row=9), provenance) is None
    stats = builder.stats
    assert (stats.records_in, stats.records_built, stats.records_invalid) == (2, 0, 2)
    assert stats.balanced()
    assert [(r.file_name, r.row_number, r.field) for r in stats.rejected] == [
        ("FIXTURE.zip", 7, None),
        ("FIXTURE.zip", 9, None),
    ]
    assert all(r.reason.startswith("invalid record") for r in stats.rejected)
    assert stats.unmapped_components == {}
