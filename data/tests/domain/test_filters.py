import pytest
from aletheia_data.domain import Filters
from pydantic import ValidationError


def test_FR_RET_01_filters_default_empty() -> None:
    filters = Filters()
    assert filters.is_empty()
    assert filters.model_dump(exclude_none=True) == {}


def test_FR_RET_01_filters_normalise_make_and_model_to_canonical() -> None:
    filters = Filters(make=" ford ", model="f-150  lightning")
    assert (filters.make, filters.model) == ("FORD", "F-150 LIGHTNING")
    assert not filters.is_empty()


def test_FR_RET_01_blank_make_or_model_means_no_filter() -> None:
    filters = Filters(make="  ", model="")
    assert filters.make is None
    assert filters.model is None
    assert filters.is_empty()


def test_FR_RET_01_year_range_valid() -> None:
    filters = Filters(year_from=2019, year_to=2025)
    assert (filters.year_from, filters.year_to) == (2019, 2025)
    assert Filters(year_from=2022, year_to=2022).year_from == 2022


def test_FR_RET_01_year_from_after_year_to_rejected() -> None:
    with pytest.raises(ValidationError, match="year_from"):
        Filters(year_from=2024, year_to=2021)


def test_FR_RET_01_single_sided_year_ranges_allowed() -> None:
    assert Filters(year_from=2023).year_to is None
    assert Filters(year_to=2021).year_from is None


@pytest.mark.parametrize("year", [2018, 2026, 1999])
def test_FR_RET_01_years_follow_openapi_bounds(year: int) -> None:
    with pytest.raises(ValidationError):
        Filters(year_from=year)
    with pytest.raises(ValidationError):
        Filters(year_to=year)


def test_FR_RET_01_components_trimmed_and_deduplicated_in_order() -> None:
    filters = Filters(components=[" Brakes ", "Engine", "Brakes", "", "  "])
    assert filters.components == ["Brakes", "Engine"]


def test_FR_RET_01_empty_components_means_no_filter() -> None:
    assert Filters(components=[]).components is None
    assert Filters(components=[" "]).components is None
    assert Filters(components=[]).is_empty()


def test_FR_RET_01_unknown_field_rejected() -> None:
    with pytest.raises(ValidationError):
        Filters.model_validate({"make": "FORD", "year": 2022})


def test_FR_RET_01_json_round_trip_uses_openapi_field_names() -> None:
    filters = Filters(make="ford", model="Mustang", year_from=2020, year_to=2023, components=["Brakes"])
    payload = filters.model_dump(mode="json", exclude_none=True)
    assert payload == {
        "make": "FORD",
        "model": "MUSTANG",
        "year_from": 2020,
        "year_to": 2023,
        "components": ["Brakes"],
    }
    assert Filters.model_validate(payload) == filters
