"""Refusal text, coverage and suggestions (FR-GEN-04, UC-05)."""

from __future__ import annotations

import datetime

import pytest
from aletheia_api.generation.refusal import CoverageCache, coverage_text, refusal_text, suggestions
from aletheia_api.repositories.record_repo import CoverageInfo, RecordInfo
from aletheia_api.retrieval.models import Filters, RetrievalError

COVERAGE = CoverageInfo(2019, 2025, datetime.date(2026, 11, 28))


def info(make: str = "Ford", model: str = "F-150") -> RecordInfo:
    return RecordInfo(
        record_id="recall:X",
        type="recall",
        source_id="X",
        title="t",
        vehicle_summary="v",
        makes=[make],
        models=[model],
    )


# --- coverage text ----------------------------------------------------------------------------


def test_FR_GEN_04_coverage_text_names_years_source_and_last_load_date_in_english() -> None:
    text = coverage_text("en", COVERAGE)
    assert "model years 2019 to 2025" in text
    assert "NHTSA recalls and complaints" in text
    assert "last loaded 2026-11-28" in text


def test_FR_GEN_04_coverage_text_in_german() -> None:
    text = coverage_text("de", COVERAGE)
    assert "Modelljahre 2019 bis 2025" in text
    assert "Stand 28.11.2026" in text


def test_FR_GEN_04_without_database_coverage_the_default_scope_is_stated() -> None:
    text = coverage_text("en", None)
    assert "2019 to 2025" in text and "last loaded" not in text
    partly = coverage_text("en", CoverageInfo(None, None, None))
    assert "2019 to 2025" in partly


def test_FR_GEN_04_coverage_uses_the_loaded_year_range() -> None:
    assert "2021 to 2023" in coverage_text("en", CoverageInfo(2021, 2023, None))


@pytest.mark.parametrize("language", ["en", "de"])
def test_FR_GEN_04_refusal_text_has_the_not_covered_message_and_the_coverage(language: str) -> None:
    text = refusal_text(language, COVERAGE)  # type: ignore[arg-type]
    assert coverage_text(language, COVERAGE) in text  # type: ignore[arg-type]
    assert "[1]" not in text  # no citations
    if language == "en":
        assert "can't answer that from the data" in text
    else:
        assert "nicht beantworten" in text


# --- suggestions ------------------------------------------------------------------------------


def test_FR_GEN_04_suggestions_use_the_filters_of_the_user() -> None:
    result = suggestions("en", Filters(make="FORD", model="F-150"), [info()])
    assert result == [
        "Are there recalls for the Ford F-150?",
        "What do owners complain about with the Ford F-150?",
    ]


def test_FR_GEN_04_suggestions_for_a_make_only_filter() -> None:
    assert suggestions("en", Filters(make="TESLA"), [])[0] == "Are there recalls for the Tesla vehicles?"
    assert suggestions("de", Filters(make="TESLA"), [])[0] == "Gibt es Rückrufe für Tesla-Fahrzeuge?"


def test_FR_GEN_04_without_filters_the_vehicle_of_the_nearest_record_is_used() -> None:
    result = suggestions("en", Filters(), [info("Toyota", "Camry")])
    assert result[0] == "Are there recalls for the Toyota Camry?"


def test_FR_GEN_04_suggestions_in_german() -> None:
    result = suggestions("de", Filters(), [info("Toyota", "Camry")])
    assert result == [
        "Gibt es Rückrufe für Toyota Camry?",
        "Worüber beschweren sich Halter bei Toyota Camry?",
    ]


@pytest.mark.parametrize("language", ["en", "de"])
def test_FR_GEN_04_generic_suggestions_when_nothing_is_known(language: str) -> None:
    result = suggestions(language, Filters(), [])  # type: ignore[arg-type]
    assert len(result) == 2
    assert all(r.endswith("?") for r in result)


def test_FR_GEN_04_at_most_two_suggestions_and_never_record_text() -> None:
    result = suggestions("en", Filters(make="FORD"), [info(), info("Honda", "Civic")])
    assert len(result) <= 2
    assert all("recall:X" not in r for r in result)


def test_FR_GEN_04_filter_names_are_shown_with_the_display_form_of_the_data() -> None:
    result = suggestions("en", Filters(make="BMW", model="X5"), [info("BMW", "X5")])
    assert result[0] == "Are there recalls for the BMW X5?"  # not "Bmw"


# --- coverage cache ---------------------------------------------------------------------------


class Loader:
    def __init__(self, *values: CoverageInfo | Exception) -> None:
        self.values = list(values)
        self.calls = 0

    def __call__(self) -> CoverageInfo:
        value = self.values[min(self.calls, len(self.values) - 1)]
        self.calls += 1
        if isinstance(value, Exception):
            raise value
        return value


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_FR_GEN_04_coverage_is_read_once_per_ttl() -> None:
    loader, clock = Loader(COVERAGE), Clock()
    cache = CoverageCache(loader, ttl=60, clock=clock)
    assert cache.get() == COVERAGE
    clock.now = 59
    assert cache.get() == COVERAGE
    assert loader.calls == 1
    clock.now = 61
    cache.get()
    assert loader.calls == 2


def test_FR_GEN_04_a_database_error_gives_none_and_is_retried_next_time() -> None:
    loader = Loader(RetrievalError("down"), COVERAGE)
    cache = CoverageCache(loader, ttl=60, clock=Clock())
    assert cache.get() is None
    assert cache.get() == COVERAGE


def test_FR_GEN_04_an_older_value_is_kept_when_a_refresh_fails() -> None:
    loader, clock = Loader(COVERAGE, RetrievalError("down")), Clock()
    cache = CoverageCache(loader, ttl=60, clock=clock)
    cache.get()
    clock.now = 100
    assert cache.get() == COVERAGE
