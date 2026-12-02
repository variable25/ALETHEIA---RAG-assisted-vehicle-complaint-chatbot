"""Tests for the load scope (FR-ING-04, decision D-08)."""

from __future__ import annotations

from pathlib import Path

import pytest
from aletheia_data.ingestion.parse_complaints import parse_complaints
from aletheia_data.ingestion.parse_recalls import parse_recalls
from aletheia_data.ingestion.scope import (
    DEFAULT_SCOPE,
    LoadScope,
    ScopeDecision,
    ScopeFilter,
)
from pydantic import ValidationError

# ---------------------------------------------------------------- LoadScope model


def test_FR_ING_04_default_scope_is_all_light_vehicles_2019_to_2025() -> None:
    assert DEFAULT_SCOPE.makes == "all_light"
    assert (DEFAULT_SCOPE.year_from, DEFAULT_SCOPE.year_to) == (2019, 2025)
    assert DEFAULT_SCOPE.to_json() == {"makes": "all_light", "year_from": 2019, "year_to": 2025}


def test_FR_ING_04_scope_round_trips_the_ingestion_runs_jsonb() -> None:
    stored = {"makes": ["Ford", "Tesla"], "year_from": 2020, "year_to": 2022}
    scope = LoadScope.model_validate(stored)
    assert scope.makes == ["FORD", "TESLA"]
    assert LoadScope.model_validate(scope.to_json()) == scope


def test_FR_ING_04_scope_makes_are_canonical_and_deduplicated() -> None:
    scope = LoadScope(makes=["ford", " Ford ", "TESLA"])
    assert scope.makes == ["FORD", "TESLA"]


@pytest.mark.parametrize(
    "bad",
    [
        {"makes": []},
        {"makes": ["  "]},
        {"year_from": 2025, "year_to": 2019},
        {"year_from": 1949},
        {"year_to": 2101},
        {"unknown": 1},
    ],
)
def test_FR_ING_04_invalid_scope_is_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        LoadScope.model_validate(bad)


# ---------------------------------------------------------------- vehicle decisions


def test_FR_ING_04_model_year_range_is_inclusive() -> None:
    scope_filter = ScopeFilter()
    assert scope_filter.decide("FORD", 2018) is ScopeDecision.OUT_OF_YEARS
    assert scope_filter.decide("FORD", 2019) is ScopeDecision.IN_SCOPE
    assert scope_filter.decide("FORD", 2025) is ScopeDecision.IN_SCOPE
    assert scope_filter.decide("FORD", 2026) is ScopeDecision.OUT_OF_YEARS


def test_FR_ING_04_denied_make_is_out_of_scope_in_any_case() -> None:
    scope_filter = ScopeFilter()
    for make in ("WINNEBAGO", "Forest River", "  harley-davidson ", "KZRV", "FREIGHTLINER"):
        assert scope_filter.decide(make, 2022) is ScopeDecision.DENIED_MAKE, make


def test_FR_ING_04_year_rule_is_checked_before_the_deny_list() -> None:
    assert ScopeFilter().decide("WINNEBAGO", 2010) is ScopeDecision.OUT_OF_YEARS


def test_FR_ING_04_explicit_make_list_keeps_only_those_makes() -> None:
    scope_filter = ScopeFilter(LoadScope(makes=["Ford", "Tesla"], year_from=2020, year_to=2022))
    assert scope_filter.is_in_scope("FORD", 2021)
    assert scope_filter.is_in_scope("Tesla", 2022)
    assert scope_filter.decide("TOYOTA", 2021) is ScopeDecision.NOT_IN_MAKE_LIST
    assert scope_filter.decide("FORD", 2019) is ScopeDecision.OUT_OF_YEARS
    assert scope_filter.decide("FORD", 2023) is ScopeDecision.OUT_OF_YEARS


def test_FR_ING_04_deny_list_still_applies_to_an_explicit_make_list() -> None:
    scope_filter = ScopeFilter(LoadScope(makes=["Winnebago", "Ford"]))
    assert scope_filter.decide("WINNEBAGO", 2021) is ScopeDecision.DENIED_MAKE
    assert scope_filter.is_in_scope("FORD", 2021)


def test_FR_ING_04_make_aliases_apply_to_scope_matching() -> None:
    by_alias = ScopeFilter(LoadScope(makes=["MERCEDES"]))
    assert by_alias.is_in_scope("MERCEDES-BENZ", 2021)
    assert by_alias.is_in_scope("MERCEDES BENZ", 2021)
    by_canonical = ScopeFilter(LoadScope(makes=["Mercedes-Benz"]))
    assert by_canonical.is_in_scope("MERCEDES", 2021)


def test_FR_ING_04_decide_is_pure_and_row_filter_counts() -> None:
    scope_filter = ScopeFilter()
    scope_filter.decide("FORD", 2021)
    assert scope_filter.counts.rows_checked == 0
    assert scope_filter.row_filter("FORD", "F-150", 2021) is True
    assert scope_filter.row_filter("FORD", "F-150", 2010) is False
    assert scope_filter.row_filter("WINNEBAGO", "VIEW", 2021) is False
    counts = scope_filter.counts
    assert (counts.rows_checked, counts.rows_in_scope) == (3, 1)
    assert (counts.rows_out_of_years, counts.rows_denied_make, counts.rows_not_in_make_list) == (1, 1, 0)
    assert counts.rows_out_of_scope == 2


def test_FR_ING_04_row_filter_with_make_list_counts_other_makes() -> None:
    scope_filter = ScopeFilter(LoadScope(makes=["FORD"]))
    assert scope_filter.row_filter("TOYOTA", "CAMRY", 2021) is False
    assert scope_filter.counts.rows_not_in_make_list == 1


# ---------------------------------------------------------------- parser hook


def test_FR_ING_04_row_filter_plugs_into_the_complaint_parser(complaints_fixture: Path) -> None:
    scope_filter = ScopeFilter(LoadScope(makes=["Ford"], year_from=2020, year_to=2022))
    stream = parse_complaints(complaints_fixture, row_filter=scope_filter.row_filter)
    result = stream.collect()
    assert {r.odi_number for r in result.records} == {"11000001", "11000012"}
    stats = result.stats
    assert stats.rows_skipped_filter == scope_filter.counts.rows_out_of_scope > 0
    assert stats.rows_balance()
    # Only the in-scope vehicles of a multi-vehicle complaint survive.
    two_vehicles = next(r for r in result.records if r.odi_number == "11000012")
    assert {v.model_year for v in two_vehicles.vehicles} == {2020}


def test_FR_ING_04_row_filter_plugs_into_the_recall_parser(recalls_fixture: Path) -> None:
    scope_filter = ScopeFilter(LoadScope(makes=["Tesla"], year_from=2022, year_to=2022))
    result = parse_recalls(recalls_fixture, row_filter=scope_filter.row_filter).collect()
    assert [r.campaign_number for r in result.records] == ["23V456000"]
    campaign = result.records[0]
    assert {(v.model, v.model_year) for v in campaign.vehicles} == {("MODEL 3", 2022), ("MODEL Y", 2022)}
    assert result.stats.rows_balance()
