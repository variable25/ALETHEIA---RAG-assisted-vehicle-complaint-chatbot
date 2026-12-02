import pytest
from aletheia_data.domain import ComponentRef, Vehicle, canonical_name, compute_vehicle_summary
from pydantic import ValidationError

EN = chr(0x2013)  # en dash in year ranges


def vehicle(make: str = "TESLA", model: str = "MODEL 3", year: int = 2022) -> Vehicle:
    return _v(make, make.title(), model, model.title(), year)


def _v(make: str, make_display: str, model: str, model_display: str, year: int) -> Vehicle:
    return Vehicle(
        make=make, make_display=make_display, model=model, model_display=model_display, model_year=year
    )


def test_FR_ING_03_canonical_name_upper_trimmed() -> None:
    assert canonical_name("  Ford  ") == "FORD"
    assert canonical_name("f-150  lightning") == "F-150 LIGHTNING"


def test_FR_ING_03_vehicle_requires_canonical_make_and_model() -> None:
    with pytest.raises(ValidationError, match="canonical"):
        _v("Ford", "Ford", "F-150", "F-150", 2021)
    with pytest.raises(ValidationError, match="canonical"):
        _v("FORD", "Ford", "f-150", "F-150", 2021)


@pytest.mark.parametrize("year", [1949, 2101, 0])
def test_FR_ING_02_vehicle_rejects_model_year_out_of_range(year: int) -> None:
    with pytest.raises(ValidationError):
        vehicle(year=year)


@pytest.mark.parametrize("year", [1950, 2019, 2100])
def test_FR_ING_02_vehicle_accepts_model_year_in_range(year: int) -> None:
    assert vehicle(year=year).model_year == year


def test_FR_ING_02_vehicle_rejects_blank_fields() -> None:
    with pytest.raises(ValidationError):
        _v("FORD", " ", "F-150", "F-150", 2021)
    with pytest.raises(ValidationError):
        _v("", "Ford", "F-150", "F-150", 2021)


def test_FR_ING_02_vehicle_is_frozen_and_forbids_extras() -> None:
    v = vehicle()
    with pytest.raises(ValidationError):
        v.model_year = 2023  # type: ignore[misc]
    with pytest.raises(ValidationError):
        Vehicle.model_validate({**v.model_dump(), "trim": "LR"})


def test_FR_ING_03_component_ref_requires_both_values() -> None:
    assert ComponentRef(component="Brakes", component_raw="SERVICE BRAKES").component == "Brakes"
    with pytest.raises(ValidationError):
        ComponentRef(component="", component_raw="X")
    with pytest.raises(ValidationError):
        ComponentRef(component="Brakes", component_raw=" ")


def test_FR_ING_03_vehicle_summary_single() -> None:
    assert compute_vehicle_summary([vehicle()]) == "Tesla Model 3 · 2022"


def test_FR_ING_03_vehicle_summary_same_model_year_range() -> None:
    vehicles = [vehicle(year=2021), vehicle(year=2019), vehicle(year=2022)]
    assert compute_vehicle_summary(vehicles) == f"Tesla Model 3 · 2019{EN}2022"


def test_FR_ING_03_vehicle_summary_several_models_one_make() -> None:
    vehicles = [
        vehicle(model="MODEL Y", year=2022),
        vehicle(model="MODEL 3", year=2019),
        vehicle(model="MODEL Y", year=2020),
    ]
    assert compute_vehicle_summary(vehicles) == f"Tesla Model 3, Model Y · 2019{EN}2022"


def test_FR_ING_03_vehicle_summary_several_makes_sorted_by_make() -> None:
    vehicles = [
        _v("TOYOTA", "Toyota", "CAMRY", "Camry", 2022),
        _v("FORD", "Ford", "F-150", "F-150", 2021),
    ]
    assert compute_vehicle_summary(vehicles) == "Ford F-150 · 2021; Toyota Camry · 2022"


def test_FR_ING_03_vehicle_summary_truncates_after_three_makes() -> None:
    vehicles = [_v(m.upper(), m, "X", "X", 2020) for m in ["Audi", "BMW", "Chevrolet", "Dodge", "Ford"]]
    assert compute_vehicle_summary(vehicles) == ("Audi X · 2020; BMW X · 2020; Chevrolet X · 2020; +2 more")


def test_FR_ING_03_vehicle_summary_truncates_models_after_three() -> None:
    vehicles = [_v("FORD", "Ford", f"M{i}", f"M{i}", 2019 + i % 3) for i in range(6)]
    assert compute_vehicle_summary(vehicles) == f"Ford M0, M1, M2 +3 more · 2019{EN}2021"


def test_FR_ING_03_vehicle_summary_is_order_independent() -> None:
    vehicles = [
        _v("TOYOTA", "Toyota", "CAMRY", "Camry", 2022),
        _v("FORD", "Ford", "F-150", "F-150", 2021),
        _v("FORD", "Ford", "BRONCO", "Bronco", 2020),
    ]
    assert compute_vehicle_summary(vehicles) == compute_vehicle_summary(list(reversed(vehicles)))
    assert compute_vehicle_summary(vehicles) == f"Ford Bronco, F-150 · 2020{EN}2021; Toyota Camry · 2022"


def test_FR_ING_03_vehicle_summary_rejects_empty() -> None:
    with pytest.raises(ValueError, match="empty"):
        compute_vehicle_summary([])
