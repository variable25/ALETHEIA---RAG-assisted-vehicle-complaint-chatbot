"""Tests for the reference data loaders (FR-ING-03 component taxonomy, FR-ING-04 make deny-list)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from aletheia_data.reference import (
    DENY_LIST_FILENAME,
    REFERENCE_DIR_ENV,
    TAXONOMY_FILENAME,
    ReferenceDataError,
    load_component_taxonomy,
    load_make_deny_list,
    normalise_component_path,
    reference_dir,
)

PASSENGER_MAKES = [
    "Ford", "Chevrolet", "Ram", "GMC", "Tesla", "Toyota", "Honda", "Mercedes-Benz", "BMW", "Volkswagen",
    "Audi", "Rivian", "Lucid", "Polestar", "Mitsubishi", "Mazda", "Subaru", "Kia", "Hyundai", "Nissan",
    "Jeep", "Chrysler", "Dodge", "Cadillac", "Lincoln", "Buick", "Acura", "Lexus", "Infiniti", "Genesis",
    "Volvo", "Land Rover", "Jaguar", "Porsche", "Mini", "Fiat", "Alfa Romeo", "Maserati", "Bentley",
    "Rolls-Royce", "Lotus", "McLaren", "Ferrari", "Lamborghini", "Aston Martin", "Fisker", "Smart",
    "Scion", "Saturn", "Pontiac", "Hummer", "Workhorse",
]  # fmt: skip


# ---------------------------------------------------------------- taxonomy: mapping behaviour


def test_FR_ING_03_airbag_strings_map_to_airbags() -> None:
    tax = load_component_taxonomy()
    assert tax.map_component("AIR BAGS") == "Airbags"
    assert tax.map_component("AIR BAGS:FRONTAL:DRIVER SIDE") == "Airbags"
    assert tax.map_component("OCCUPANT CLASSIFICATION SYSTEM") == "Airbags"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("SERVICE BRAKES", "Brakes"),
        ("SERVICE BRAKES, HYDRAULIC:FOUNDATION COMPONENTS", "Brakes"),
        ("SERVICE BRAKES, AIR", "Brakes"),
        ("PARKING BRAKE", "Brakes"),
        ("ELECTRICAL SYSTEM:IGNITION", "Electrical system"),
        ("FUEL SYSTEM, GASOLINE:DELIVERY:FUEL PUMP", "Fuel system"),
        ("FUEL SYSTEM, DIESEL", "Fuel system"),
        ("FUEL SYSTEM, OTHER", "Fuel system"),
        ("FORWARD COLLISION AVOIDANCE:AUTOMATIC EMERGENCY BRAKING", "Driver assistance & stability"),
        ("LANE DEPARTURE", "Driver assistance & stability"),
        ("ELECTRONIC STABILITY CONTROL (ESC)", "Driver assistance & stability"),
        ("TRACTION CONTROL SYSTEM", "Driver assistance & stability"),
        ("BACK OVER PREVENTION:BACKOVER PREVENTION CAMERA", "Back-over prevention"),
        ("VISIBILITY:WIPER/WASHER", "Visibility"),
        ("STEERING:COLUMN", "Steering"),
        ("POWER TRAIN:AUTOMATIC TRANSMISSION", "Powertrain & transmission"),
        ("ENGINE AND ENGINE COOLING:ENGINE", "Engine & cooling"),
        ("ENGINE", "Engine & cooling"),
        ("SUSPENSION:FRONT:SPRINGS", "Suspension"),
        ("WHEELS", "Tires & wheels"),
        ("TIRES", "Tires & wheels"),
        ("SEAT BELTS", "Seat belts & seats"),
        ("SEATS", "Seat belts & seats"),
        ("STRUCTURE", "Structure & body"),
        ("LATCHES/LOCKS/LINKAGES", "Latches & locks"),
        ("LATCHES", "Latches & locks"),
        ("EXTERIOR LIGHTING", "Exterior lighting"),
        ("VEHICLE SPEED CONTROL", "Speed control & accelerator"),
        ("ACCELERATOR PEDALS", "Speed control & accelerator"),
        ("CHILD SEAT", "Child seats"),
        ("COMMUNICATIONS", "Electrical system"),
        ("HYBRID PROPULSION SYSTEM", "EV & hybrid propulsion"),
        ("EQUIPMENT", "Other"),
        ("TRAILER HITCHES", "Other"),
        ("UNKNOWN OR OTHER", "Other"),
    ],
)
def test_FR_ING_03_nhtsa_component_strings_map_to_taxonomy(raw: str, expected: str) -> None:
    tax = load_component_taxonomy()
    assert tax.map_component(raw) == expected
    assert tax.map_component_strict(raw) == expected


def test_FR_ING_03_longest_prefix_wins_for_ev_battery_under_electrical_system() -> None:
    tax = load_component_taxonomy()
    battery = "ELECTRICAL SYSTEM:PROPULSION SYSTEM / HYBRID PROPULSION SYSTEM:HIGH VOLTAGE BATTERY"
    assert tax.map_component(battery) == "EV & hybrid propulsion"
    assert tax.map_component("ELECTRICAL SYSTEM:PROPULSION SYSTEM:TRACTION MOTOR") == "EV & hybrid propulsion"
    # The generic top-level rule still covers everything else under ELECTRICAL SYSTEM.
    assert tax.map_component("ELECTRICAL SYSTEM:WIRING") == "Electrical system"


def test_FR_ING_03_matching_ignores_case_and_whitespace() -> None:
    tax = load_component_taxonomy()
    assert tax.map_component("  air bags : frontal ") == "Airbags"
    assert tax.map_component("service   brakes,  hydraulic") == "Brakes"
    assert normalise_component_path("Air Bags : Frontal:Driver  Side:") == (
        "AIR BAGS",
        "FRONTAL",
        "DRIVER SIDE",
    )


def test_FR_ING_03_prefix_matches_whole_segments_only() -> None:
    tax = load_component_taxonomy()
    # "SEATS" is a rule; "SEATS AND SOMETHING" must not match by string prefix.
    assert tax.map_component_strict("SEATS AND SOMETHING") is None
    assert tax.map_component_strict("STEERINGWHEEL") is None


def test_FR_ING_03_unmapped_component_reported_and_mapped_to_other() -> None:
    tax = load_component_taxonomy()
    raw = "FLUX CAPACITOR:MAIN"
    assert tax.map_component_strict(raw) is None  # the ingestion report lists this string
    assert tax.map_component(raw) == "Other"


def test_FR_ING_03_explicit_other_rules_are_mapped_not_unmapped() -> None:
    tax = load_component_taxonomy()
    assert tax.map_component_strict("UNKNOWN OR OTHER") == "Other"
    assert tax.map_component_strict("EQUIPMENT:ELECTRICAL") == "Other"


def test_FR_ING_03_blank_component_is_unmapped() -> None:
    tax = load_component_taxonomy()
    assert tax.map_component_strict("") is None
    assert tax.map_component_strict("   ") is None
    assert tax.map_component("") == "Other"


# ---------------------------------------------------------------- taxonomy: file contract


def test_FR_ING_03_taxonomy_has_at_most_20_values_plus_other() -> None:
    tax = load_component_taxonomy()
    assert 0 < len(tax.values) <= 20
    assert "Other" not in tax.values
    assert tax.other_value == "Other"
    assert tax.taxonomy_values == (*tax.values, "Other")
    assert len(tax.taxonomy_values) <= 21


def test_FR_ING_03_taxonomy_version_present() -> None:
    assert load_component_taxonomy().version == "v1.2"


def test_FR_ING_03_every_rule_target_is_a_declared_taxonomy_value() -> None:
    tax = load_component_taxonomy()
    assert set(tax.rules.values()) <= set(tax.taxonomy_values)


def test_FR_ING_03_every_declared_value_is_used_by_a_rule() -> None:
    tax = load_component_taxonomy()
    assert set(tax.values) <= set(tax.rules.values())


def test_FR_ING_03_taxonomy_file_has_no_duplicate_rules() -> None:
    raw = json.loads((reference_dir() / TAXONOMY_FILENAME).read_text(encoding="utf-8"))
    prefixes = [normalise_component_path(rule["prefix"]) for rule in raw["rules"]]
    assert len(prefixes) == len(set(prefixes))
    assert len(load_component_taxonomy().rules) == len(prefixes)


def _write_taxonomy(path: Path, doc: dict[str, object]) -> Path:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_FR_ING_03_loader_rejects_more_than_20_values(tmp_path: Path) -> None:
    doc = {"version": "t", "other_value": "Other", "values": [f"V{i}" for i in range(21)], "rules": []}
    with pytest.raises(ReferenceDataError, match="at most 20"):
        load_component_taxonomy(_write_taxonomy(tmp_path / "t.json", doc))


def test_FR_ING_03_loader_rejects_rule_with_undeclared_target(tmp_path: Path) -> None:
    doc = {
        "version": "t",
        "other_value": "Other",
        "values": ["Brakes"],
        "rules": [{"prefix": "SERVICE BRAKES", "value": "Braeks"}],
    }
    with pytest.raises(ReferenceDataError, match="undeclared value"):
        load_component_taxonomy(_write_taxonomy(tmp_path / "t.json", doc))


def test_FR_ING_03_loader_rejects_duplicate_rules_after_normalisation(tmp_path: Path) -> None:
    doc = {
        "version": "t",
        "other_value": "Other",
        "values": ["Brakes"],
        "rules": [
            {"prefix": "SERVICE BRAKES", "value": "Brakes"},
            {"prefix": "service  brakes", "value": "Brakes"},
        ],
    }
    with pytest.raises(ReferenceDataError, match="duplicate rule"):
        load_component_taxonomy(_write_taxonomy(tmp_path / "t.json", doc))


def test_FR_ING_03_loader_rejects_missing_version(tmp_path: Path) -> None:
    doc = {"other_value": "Other", "values": ["Brakes"], "rules": []}
    with pytest.raises(ReferenceDataError, match="version"):
        load_component_taxonomy(_write_taxonomy(tmp_path / "t.json", doc))


def test_FR_ING_03_reference_dir_honours_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = {
        "version": "custom",
        "other_value": "Other",
        "values": ["Brakes"],
        "rules": [{"prefix": "SERVICE BRAKES", "value": "Brakes"}],
    }
    _write_taxonomy(tmp_path / TAXONOMY_FILENAME, doc)
    monkeypatch.setenv(REFERENCE_DIR_ENV, str(tmp_path))
    assert reference_dir() == tmp_path
    assert load_component_taxonomy().version == "custom"


def test_FR_ING_03_default_reference_dir_holds_both_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(REFERENCE_DIR_ENV, raising=False)
    assert (reference_dir() / TAXONOMY_FILENAME).is_file()
    assert (reference_dir() / DENY_LIST_FILENAME).is_file()


# ---------------------------------------------------------------- deny list


def test_FR_ING_04_rv_make_denied() -> None:
    deny = load_make_deny_list()
    for make in ["WINNEBAGO", "FOREST RIVER", "THOR MOTOR COACH", "KEYSTONE RV", "GRAND DESIGN", "JAYCO"]:
        assert deny.is_denied_make(make), make


def test_FR_ING_04_trailer_heavy_truck_bus_motorcycle_makes_denied() -> None:
    deny = load_make_deny_list()
    for make in [
        "WABASH", "GREAT DANE", "HYUNDAI TRANSLEAD",  # trailers
        "FREIGHTLINER", "KENWORTH", "PETERBILT", "MACK", "VOLVO TRUCKS", "INTERNATIONAL", "HINO",  # trucks
        "BLUE BIRD", "GILLIG", "NEW FLYER", "PREVOST",  # buses
        "HARLEY-DAVIDSON", "DUCATI", "KAWASAKI", "YAMAHA", "POLARIS", "CAN-AM", "KTM",  # powersports
    ]:  # fmt: skip
        assert deny.is_denied_make(make), make


def test_FR_ING_04_denial_is_case_and_whitespace_insensitive() -> None:
    deny = load_make_deny_list()
    assert deny.is_denied_make("Winnebago")
    assert deny.is_denied_make("  forest   river ")
    assert deny.is_denied_make("Harley-Davidson")


def test_FR_ING_04_passenger_makes_not_denied() -> None:
    deny = load_make_deny_list()
    denied = [make for make in PASSENGER_MAKES if deny.is_denied_make(make)]
    assert denied == []


def test_FR_ING_04_match_is_exact_not_substring() -> None:
    deny = load_make_deny_list()
    assert deny.is_denied_make("MITSUBISHI FUSO")
    assert not deny.is_denied_make("MITSUBISHI")
    assert deny.is_denied_make("VOLVO TRUCKS")
    assert not deny.is_denied_make("VOLVO")
    assert not deny.is_denied_make("")
    assert not deny.is_denied_make("TESLA MOTORS WINNEBAGO")


def test_FR_ING_04_deny_list_file_is_canonical_uppercase_without_duplicates() -> None:
    lines = [
        line.strip()
        for line in (reference_dir() / DENY_LIST_FILENAME).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines, "deny list must not be empty"
    assert all(line == " ".join(line.split()).upper() for line in lines)
    assert len(lines) == len(set(lines))
    assert len(load_make_deny_list().makes) == len(lines)


def test_FR_ING_04_deny_list_version_present() -> None:
    assert load_make_deny_list().version == "v1.1"


def test_FR_ING_04_loader_rejects_duplicate_and_unversioned_files(tmp_path: Path) -> None:
    dup = tmp_path / "dup.txt"
    dup.write_text("# version: t\nWINNEBAGO\nwinnebago\n", encoding="utf-8")
    with pytest.raises(ReferenceDataError, match="duplicate make"):
        load_make_deny_list(dup)
    unversioned = tmp_path / "nov.txt"
    unversioned.write_text("WINNEBAGO\n", encoding="utf-8")
    with pytest.raises(ReferenceDataError, match="version"):
        load_make_deny_list(unversioned)


def test_FR_ING_04_loader_ignores_comments_and_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "ok.txt"
    path.write_text("# version: t1\n\n# a comment\nWINNEBAGO\n  Thor  \n", encoding="utf-8")
    deny = load_make_deny_list(path)
    assert deny.version == "t1"
    assert deny.makes == frozenset({"WINNEBAGO", "THOR"})


def test_FR_ING_03_missing_or_invalid_reference_file_raises_reference_data_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(ReferenceDataError):
        load_component_taxonomy(missing)
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ReferenceDataError):
        load_component_taxonomy(broken)


def test_FR_ING_04_missing_deny_list_file_raises_reference_data_error(tmp_path: Path) -> None:
    with pytest.raises(ReferenceDataError):
        load_make_deny_list(tmp_path / "missing.txt")


def test_FR_ING_04_spelling_variants_of_powersports_makes_denied() -> None:
    deny = load_make_deny_list()
    for make in ("CAN-AM", "CAN AM", "SKI-DOO", "SKI DOO", "E-Z-GO", "E Z GO"):
        assert deny.is_denied_make(make)
