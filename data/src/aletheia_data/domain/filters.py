"""Retrieval filters (OpenAPI ``Filters``; applied as hard constraints in both searches, FR-RET-01)."""

from typing import Annotated, Final, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .vehicles import canonical_name

# Year bounds of the OpenAPI schema: the model years in scope (D-08).
FILTER_YEAR_MIN: Final = 2019
FILTER_YEAR_MAX: Final = 2025

_Year = Annotated[int, Field(ge=FILTER_YEAR_MIN, le=FILTER_YEAR_MAX)]


class Filters(BaseModel):
    """Optional filters on make, model, model year range and components.

    Make and model are normalised to the canonical upper case used in ``record_vehicles`` (so
    ``"ford"`` becomes ``"FORD"``); a blank value means "no filter". Components are taxonomy values
    (for example ``"Brakes"``), trimmed and de-duplicated; an empty list means "no filter".
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    make: str | None = None
    model: str | None = None
    year_from: _Year | None = None
    year_to: _Year | None = None
    components: list[str] | None = None

    @field_validator("make", "model")
    @classmethod
    def _canonical(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return canonical_name(value) or None

    @field_validator("components")
    @classmethod
    def _clean_components(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        for item in value:
            name = " ".join(item.split())
            if name and name not in cleaned:
                cleaned.append(name)
        return cleaned or None

    @model_validator(mode="after")
    def _year_order(self) -> Self:
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError("year_from must not be greater than year_to")
        return self

    def is_empty(self) -> bool:
        """True when no filter is set."""
        return all(
            value is None for value in (self.make, self.model, self.year_from, self.year_to, self.components)
        )
