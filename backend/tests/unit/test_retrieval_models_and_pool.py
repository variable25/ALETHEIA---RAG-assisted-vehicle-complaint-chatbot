"""Filters, retrieval settings and the connection pool factory (FR-RET-01, FR-RET-02, NFR-SEC-03)."""

from __future__ import annotations

import pytest
from aletheia_api.platform.settings import Settings
from aletheia_api.repositories.db import create_pool
from aletheia_api.retrieval.models import Filters, RetrievalSettings
from pydantic import ValidationError


def test_FR_RET_01_filters_normalise_make_and_model() -> None:
    f = Filters(make=" ford ", model="f-150", components=[" Brakes ", ""])
    assert (f.make, f.model, f.components) == ("FORD", "F-150", ["Brakes"])
    assert not f.is_empty


def test_FR_RET_01_empty_values_mean_no_filter() -> None:
    f = Filters(make="  ", model="", components=[])
    assert (f.make, f.model, f.components) == (None, None, None)
    assert f.is_empty
    assert Filters().is_empty


@pytest.mark.parametrize("field", ["year_from", "year_to"])
@pytest.mark.parametrize("year", [2018, 2026])
def test_FR_RET_01_years_follow_the_contract_range(field: str, year: int) -> None:
    with pytest.raises(ValidationError):
        Filters(**{field: year})  # type: ignore[arg-type]


def test_FR_RET_01_each_single_filter_makes_the_set_non_empty() -> None:
    for kwargs in (
        {"make": "FORD"},
        {"model": "X"},
        {"year_from": 2020},
        {"year_to": 2020},
        {"components": ["A"]},
    ):
        assert not Filters(**kwargs).is_empty  # type: ignore[arg-type]


def test_FR_RET_02_retrieval_settings_limits() -> None:
    with pytest.raises(ValidationError):
        RetrievalSettings(k_vector=0)
    with pytest.raises(ValidationError):
        RetrievalSettings(mode="semantic")  # type: ignore[arg-type]


def test_NFR_SEC_03_pool_connects_as_api_role_with_statement_timeout() -> None:
    settings = Settings(_env_file=None, aletheia_api_db_password="pw")  # type: ignore[call-arg, arg-type]

    pool = create_pool(settings, max_size=2, statement_timeout_ms=1234)

    try:
        assert pool.closed  # not opened: no connection attempt at construction
        assert "user=aletheia_api" in pool.conninfo
        assert "statement_timeout=1234" in pool.conninfo
        assert pool.max_size == 2
    finally:
        pool.close()
