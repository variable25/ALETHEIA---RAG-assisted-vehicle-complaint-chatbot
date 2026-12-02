"""Tests for make, model, component and date normalisation (FR-ING-03)."""

from __future__ import annotations

from datetime import date

import pytest
from aletheia_data.domain import canonical_name
from aletheia_data.ingestion.normalise import (
    Normaliser,
    display_component_text,
    display_make,
    display_model,
    iso_date,
)
from aletheia_data.ingestion.parse_common import ParsedVehicle
from aletheia_data.reference import load_make_aliases

# ---------------------------------------------------------------- display values


@pytest.mark.parametrize(
    ("canonical", "expected"),
    [
        ("FORD", "Ford"),
        ("TESLA", "Tesla"),
        ("KIA", "Kia"),
        ("LAND ROVER", "Land Rover"),
        ("MERCEDES-BENZ", "Mercedes-Benz"),
        ("ROLLS-ROYCE", "Rolls-Royce"),
        ("ALFA ROMEO", "Alfa Romeo"),
        ("BMW", "BMW"),
        ("GMC", "GMC"),
        ("RAM", "RAM"),
        ("MINI", "MINI"),
        ("MG", "MG"),
        ("MCLAREN", "McLaren"),
        ("VINFAST", "VinFast"),
        ("ICON EV", "Icon EV"),
    ],
)
def test_FR_ING_03_make_display_rules(canonical: str, expected: str) -> None:
    assert display_make(canonical, load_make_aliases()) == expected


@pytest.mark.parametrize(
    ("canonical", "expected"),
    [
        ("FCA US LLC", "FCA US LLC"),
        ("FORD MOTOR COMPANY", "Ford Motor Company"),
    ],
)
def test_FR_ING_03_make_display_keeps_corporate_acronyms(canonical: str, expected: str) -> None:
    assert display_make(canonical) == expected


def test_FR_ING_03_make_display_without_alias_table_is_plain_title_case() -> None:
    assert display_make("FORD") == "Ford"
    assert display_make("BMW") == "Bmw"


@pytest.mark.parametrize(
    ("canonical", "expected"),
    [
        ("MODEL 3", "Model 3"),
        ("MODEL Y", "Model Y"),
        ("F-150", "F-150"),
        ("CR-V", "CR-V"),
        ("RX 350", "RX 350"),
        ("GRAND CHEROKEE L", "Grand Cherokee L"),
        ("SILVERADO 1500", "Silverado 1500"),
        ("SILVERADO 3500HD", "Silverado 3500HD"),
        ("F-250 SUPER DUTY", "F-250 Super Duty"),
        ("RAV4", "RAV4"),
        ("XC90", "XC90"),
        ("4RUNNER", "4Runner"),
        ("ID.4", "ID.4"),
        ("MX-5 MIATA", "MX-5 Miata"),
        ("GLE 350", "GLE 350"),
        ("OUTLANDER PHEV", "Outlander PHEV"),
        ("MUSTANG MACH-E", "Mustang Mach-E"),
        ("E-TRON GT", "e-tron GT"),
        ("Q4 SPORTBACK E-TRON", "Q4 Sportback e-tron"),
        ("SQ6 E-TRON", "SQ6 e-tron"),
        ("SANTA FE", "Santa Fe"),
        ("SANTA FE PLUG-IN HYBRID", "Santa Fe Plug-In Hybrid"),
        ("NIRO PLUG-IN HYBRID", "Niro Plug-In Hybrid"),
        ("T-ROC", "T-Roc"),
        ("TOWN CAR", "Town Car"),
        ("CROWN VIC", "Crown Vic"),
        ("LOW CAB FORWARD 4500", "Low Cab Forward 4500"),
        ("X5 XDRIVE40I", "X5 xDrive40i"),
        ("330I XDRIVE", "330I xDrive"),
        ("X3 SDRIVE30I", "X3 sDrive30i"),
        ("XDRIVE45E IPERFORMANCE", "xDrive45e iPerformance"),
        ("ESPRINTER", "eSprinter"),
        ("FIT", "Fit"),
        ("AIR", "Air"),
        ("PROMASTER", "ProMaster"),
        ("BOLT EV", "Bolt EV"),
        ("WRANGLER 4XE", "Wrangler 4XE"),
        ("C 300", "C 300"),
        ("TRANSIT-250", "Transit-250"),
        ("Q5", "Q5"),
        ("COROLLA (HYBRID)", "Corolla (Hybrid)"),
    ],
)
def test_FR_ING_03_model_display_rules(canonical: str, expected: str) -> None:
    assert display_model(canonical) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("AIR BAGS", "Air Bags"),
        ("SERVICE BRAKES, HYDRAULIC", "Service Brakes, Hydraulic"),
        ("UNKNOWN OR OTHER", "Unknown or Other"),
        ("ELECTRONIC STABILITY CONTROL (ESC)", "Electronic Stability Control (ESC)"),
        ("LATCHES/LOCKS/LINKAGES", "Latches/Locks/Linkages"),
        ("Chest Clip, Buckle, Harness", "Chest Clip, Buckle, Harness"),
    ],
)
def test_FR_ING_03_component_title_text(raw: str, expected: str) -> None:
    assert display_component_text(raw) == expected


# ---------------------------------------------------------------- vehicles


def test_FR_ING_03_ford_and_Ford_are_one_make(normaliser: Normaliser) -> None:
    upper = normaliser.vehicle(ParsedVehicle("FORD", "F-150", 2021))
    mixed = normaliser.vehicle(ParsedVehicle("Ford", "f-150", 2021))
    assert upper == mixed
    assert (upper.make, upper.make_display) == ("FORD", "Ford")
    assert (upper.model, upper.model_display) == ("F-150", "F-150")


def test_FR_ING_03_canonical_values_match_domain_canonical_name(normaliser: Normaliser) -> None:
    vehicle = normaliser.vehicle(ParsedVehicle("  Land   Rover ", " range  rover sport", 2022))
    assert vehicle.make == canonical_name("land rover")
    assert vehicle.model == "RANGE ROVER SPORT"
    assert vehicle.model_display == "Range Rover Sport"


def test_FR_ING_03_make_alias_folds_variants_into_one_filter_value(normaliser: Normaliser) -> None:
    variants = ["MERCEDES-BENZ", "MERCEDES BENZ", "MERCEDES"]
    vehicles = normaliser.vehicles(ParsedVehicle(make, "C 300", 2021) for make in variants)
    assert len(vehicles) == 1
    assert (vehicles[0].make, vehicles[0].make_display) == ("MERCEDES-BENZ", "Mercedes-Benz")


def test_FR_ING_03_vehicles_are_deduplicated_and_sorted(normaliser: Normaliser) -> None:
    raws = [
        ParsedVehicle("TESLA", "MODEL Y", 2022),
        ParsedVehicle("FORD", "RANGER", 2020),
        ParsedVehicle("Tesla", "Model 3", 2022),
        ParsedVehicle("FORD", "F-150", 2020),
        ParsedVehicle("tesla", "MODEL Y", 2022),
    ]
    vehicles = normaliser.vehicles(raws)
    assert [(v.make, v.model, v.model_year) for v in vehicles] == [
        ("FORD", "F-150", 2020),
        ("FORD", "RANGER", 2020),
        ("TESLA", "MODEL 3", 2022),
        ("TESLA", "MODEL Y", 2022),
    ]
    assert normaliser.vehicles(reversed(raws)) == vehicles


# ---------------------------------------------------------------- components


def test_FR_ING_03_known_component_maps_to_taxonomy_value(normaliser: Normaliser) -> None:
    result = normaliser.components(["SERVICE BRAKES, HYDRAULIC:FOUNDATION COMPONENTS"])
    assert [(c.component, c.component_raw) for c in result.refs] == [
        ("Brakes", "SERVICE BRAKES, HYDRAULIC:FOUNDATION COMPONENTS")
    ]
    assert result.unmapped == ()


def test_FR_ING_03_unmapped_component_becomes_other_and_is_listed(normaliser: Normaliser) -> None:
    result = normaliser.components(["FLUX CAPACITOR:MAIN", "ENGINE"])
    by_raw = {c.component_raw: c.component for c in result.refs}
    assert by_raw == {"ENGINE": "Engine & cooling", "FLUX CAPACITOR:MAIN": "Other"}
    assert result.unmapped == ("FLUX CAPACITOR:MAIN",)


def test_FR_ING_03_explicit_other_rule_is_not_reported_as_unmapped(normaliser: Normaliser) -> None:
    result = normaliser.components(["UNKNOWN OR OTHER", "EQUIPMENT:ELECTRICAL"])
    assert {c.component for c in result.refs} == {"Other"}
    assert result.unmapped == ()


def test_FR_ING_03_components_are_deduplicated_and_sorted(normaliser: Normaliser) -> None:
    result = normaliser.components(["STEERING", "ENGINE", "STEERING"])
    assert [c.component_raw for c in result.refs] == ["ENGINE", "STEERING"]


# ---------------------------------------------------------------- dates


def test_FR_ING_03_dates_are_rendered_in_iso_8601() -> None:
    assert iso_date(date(2021, 4, 5)) == "2021-04-05"
    assert iso_date(date(2019, 12, 31)) == "2019-12-31"
    assert iso_date(None) is None
