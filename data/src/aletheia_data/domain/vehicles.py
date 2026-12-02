"""Vehicle and component value objects, plus the display summary (schema decision S-1)."""

from collections.abc import Iterable
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

MODEL_YEAR_MIN: Final = 1950
MODEL_YEAR_MAX: Final = 2100

# Summary limits (see compute_vehicle_summary).
SUMMARY_MAX_MAKES: Final = 3
SUMMARY_MAX_MODELS: Final = 3

_NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def canonical_name(value: str) -> str:
    """Canonical form of a make or model: trimmed, inner whitespace collapsed, upper-cased."""
    return " ".join(value.split()).upper()


class Vehicle(BaseModel):
    """One make / model / model year covered by a record (row of ``record_vehicles``).

    ``make`` and ``model`` are the canonical upper-case values used for filtering; the ``*_display``
    values are title-cased for people.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    make: _NonBlank
    make_display: _NonBlank
    model: _NonBlank
    model_display: _NonBlank
    model_year: Annotated[int, Field(ge=MODEL_YEAR_MIN, le=MODEL_YEAR_MAX)]

    @field_validator("make", "model")
    @classmethod
    def _must_be_canonical(cls, value: str) -> str:
        if value != canonical_name(value):
            raise ValueError(f"must be canonical upper case: {value!r}")
        return value


class ComponentRef(BaseModel):
    """A component of a record (row of ``record_components``).

    ``component`` is the taxonomy value (at most 20 values plus "Other"); ``component_raw`` is the
    original NHTSA string.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    component: _NonBlank
    component_raw: _NonBlank


_EN_DASH: Final = chr(0x2013)


def _join_years(low: int, high: int) -> str:
    return str(low) if low == high else f"{low}{_EN_DASH}{high}"


def compute_vehicle_summary(vehicles: Iterable[Vehicle]) -> str:
    """Display string for ``records.vehicle_summary``, built from the ``*_display`` fields.

    Vehicles are grouped by make. Each make renders as ``<Make> <Model>[, <Model>...] · <years>``:

    * one model, one year: ``Tesla Model 3 · 2022``
    * several models and years: ``Tesla Model 3, Model Y · 2019–2022`` (earliest and latest year of
      that make, joined with an en dash; gaps are not shown)
    * more than 3 models for one make: the first 3 (sorted) then ``+N more``, for example
      ``Ford Bronco, Edge, Escape +4 more · 2019–2023``

    Several makes are joined with ``; `` and sorted by canonical make, for example
    ``Ford F-150 · 2021; Toyota Camry · 2022``. After 3 makes the rest collapse into ``; +N more``.
    Models are sorted by canonical model, so the output is deterministic.
    Raises ValueError when no vehicles are given.
    """  # noqa: RUF002
    # canonical make -> (make display, {canonical model -> model display}, model years)
    makes: dict[str, tuple[str, dict[str, str], list[int]]] = {}
    for vehicle in sorted(vehicles, key=lambda v: (v.make, v.model, v.model_year)):
        entry = makes.setdefault(vehicle.make, (vehicle.make_display, {}, []))
        entry[1].setdefault(vehicle.model, vehicle.model_display)
        entry[2].append(vehicle.model_year)
    if not makes:
        raise ValueError("cannot summarise an empty vehicle list")

    parts: list[str] = []
    for make_display, models, years in makes.values():
        names = list(models.values())
        shown = ", ".join(names[:SUMMARY_MAX_MODELS])
        if len(names) > SUMMARY_MAX_MODELS:
            shown += f" +{len(names) - SUMMARY_MAX_MODELS} more"
        parts.append(f"{make_display} {shown} · {_join_years(min(years), max(years))}")

    summary = "; ".join(parts[:SUMMARY_MAX_MAKES])
    if len(parts) > SUMMARY_MAX_MAKES:
        summary += f"; +{len(parts) - SUMMARY_MAX_MAKES} more"
    return summary
