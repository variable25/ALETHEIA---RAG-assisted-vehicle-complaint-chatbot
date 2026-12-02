"""Regression tests for reference data v1.1 (FR-ING-03 taxonomy rules, FR-ING-04 deny-list), written
after comparing both files with the real NHTSA files (MY 2019-2025)."""

from __future__ import annotations

import pytest
from aletheia_data.reference import load_component_taxonomy, load_make_deny_list

# Raw strings that were unmapped by v1 in the real files (counts in data/reference/SOURCES.md).
V11_MAPPINGS = [
    ("VISIBILITY/WIPER", "Visibility"),
    ("Chest Clip, Buckle, Harness", "Child seats"),
    ("Carry Handle, Shell, Base", "Child seats"),
    ("Insert, Padding", "Child seats"),
    ("Tether, Lower Anchor (on car seat or vehicle)", "Child seats"),
    ("I suspect the car seat is counterfeit", "Child seats"),
    ("COMMUNICATION: AUTO CRASH NOTIFICATION", "Electrical system"),
    ("COMMUNICATION", "Electrical system"),
    ("COMMUNICATION:MANUFACTURER TELEMATICS", "Electrical system"),
    ("INTERIOR LIGHTING", "Electrical system"),
    ("SERVICE BRAKES, HYDRAULIC; AUTOHOLD BRAKE SYSTEM/BRAKE HOLD:SOFTWARE", "Brakes"),
    ("OTHER:SCHOOL BUS STOP ARM ASSEMBLY", "Other"),
    ("Other/I am not sure", "Other"),
    ("FIRERELATED", "Other"),
    ("ROLLOVER", "Other"),
    ("EQUIPMENT ADAPTIVE/MOBILITY:WHEELCHAIR RESTRAINTS/SECUREMENT:LATCH/ANCHOR:", "Other"),
    ("EQUIPMENT ADAPTIVE/MOBILITY", "Other"),
]


@pytest.mark.parametrize(("raw", "expected"), V11_MAPPINGS)
def test_FR_ING_03_v11_rules_map_strings_that_v1_missed(raw: str, expected: str) -> None:
    taxonomy = load_component_taxonomy()
    assert taxonomy.map_component_strict(raw) == expected


def test_FR_ING_03_v11_taxonomy_still_has_19_values_plus_other() -> None:
    taxonomy = load_component_taxonomy()
    assert len(taxonomy.values) == 19
    assert len(taxonomy.taxonomy_values) == 20


# Non-car makers that appeared among the kept makes of the real files before v1.1.
NON_CAR_MAKES = [
    # RV, camper, travel trailer
    "KZRV", "ENTEGRA", "JAYCO TRAVEL TRAILER", "JAYCO FIFTH WHEEL", "ESCAPE", "EAST TO WEST", "CROSSROADS",
    "HIGHLAND RIDGE TT", "ALLIANCE RV", "DYNAMAX", "STORYTELLER OVERLAND", "PRIME-TIME",
    # buses, ambulances, fire apparatus, truck bodies
    "MICRO BIRD", "SPARTAN FIRE", "SPARTAN", "KME", "BRAUN AMBULANCES", "ALTEC", "FCCC", "UTILIMASTER",
    "ROUSH CLEANTECH", "MOTIV", "ORANGE EV", "NIKOLA", "BATTLE MOTORS", "LION", "GLAVAL BUS", "TEMSA",
    # trailers
    "KENTUCKY TRAILER", "LODE KING", "BIGTEX", "TRAILSTAR", "DELCO TRAILERS",
    # equipment
    "VERMEER", "DITCH WITCH", "MORBARK", "TEREX ADVANCE",
    # powersports and low-speed
    "ARCIMOTO", "GEM", "CUSHMAN", "GASGAS", "SEA-DOO",
]  # fmt: skip

# Real passenger-car and light-truck makers seen in the real files; none may be denied.
CAR_MAKES_SEEN = [
    "FORD", "HONDA", "CHEVROLET", "TOYOTA", "JEEP", "HYUNDAI", "GMC", "KIA", "NISSAN", "MERCEDES-BENZ",
    "RAM", "TESLA", "VOLKSWAGEN", "BMW", "AUDI", "SUBARU", "ACURA", "CADILLAC", "MAZDA", "VOLVO",
    "LINCOLN", "CHRYSLER", "DODGE", "LAND ROVER", "LEXUS", "PORSCHE", "POLESTAR", "BUICK", "GENESIS",
    "FISKER", "INFINITI", "JAGUAR", "RIVIAN", "MITSUBISHI", "ALFA ROMEO", "MINI", "LUCID", "MASERATI",
    "MERCEDES-MAYBACH", "MCLAREN", "FERRARI", "LAMBORGHINI", "BENTLEY", "VINFAST", "ASTON MARTIN",
    "FIAT", "ROLLS-ROYCE", "INEOS", "KARMA", "BUGATTI", "RIMAC", "PAGANI", "KOENIGSEGG", "SMART", "ZEEKR",
    "MORGAN MOTOR COMPANY", "FARADAY FUTURE", "BRAUN", "BRAUNABILITY", "WORKHORSE",
]  # fmt: skip


@pytest.mark.parametrize("make", NON_CAR_MAKES)
def test_FR_ING_04_v11_denies_non_car_makers_seen_in_the_real_files(make: str) -> None:
    assert load_make_deny_list().is_denied_make(make)


@pytest.mark.parametrize("make", CAR_MAKES_SEEN)
def test_FR_ING_04_v11_keeps_passenger_car_and_light_truck_makers(make: str) -> None:
    assert not load_make_deny_list().is_denied_make(make)


@pytest.mark.parametrize("raw", ["NONE", "Other/Unknown"])
def test_FR_ING_03_v12_strings_seen_in_the_older_complaint_files_map_to_other(raw: str) -> None:
    taxonomy = load_component_taxonomy()
    assert taxonomy.map_component_strict(raw) == "Other"
