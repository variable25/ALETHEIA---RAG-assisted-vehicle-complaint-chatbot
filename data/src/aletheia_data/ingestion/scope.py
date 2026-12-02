"""Load scope: which source rows and vehicles enter the database (FR-ING-04, decision D-08).

The scope is stored with every ingestion run (``ingestion_runs.scope``) as
``{"makes": [...] | "all_light", "year_from": 2019, "year_to": 2025}`` and is modelled by
:class:`LoadScope`. The default is every passenger-car and light-truck make, model years 2019 to 2025.

Rules (applied to one vehicle, i.e. one make and model year)
------------------------------------------------------------
1. **Model year** within ``year_from`` to ``year_to``, inclusive.
2. **Make deny-list**: the canonical make (after alias folding) and the raw make must not be on the
   deny-list (RV, trailer, heavy-truck, bus, motorcycle and equipment makers). The deny-list **always**
   applies, also when an explicit make list is given, because the product covers passenger cars and light
   trucks only (D-08).
3. **Explicit make list**: if ``makes`` is a list, the canonical make must be in it (names are compared
   after the same canonicalisation, so ``Ford`` matches ``FORD``). ``"all_light"`` means no list.

The product-type rule (vehicle rows only) is applied by the parsers, which count those rows separately.

Record level
------------
A record is in scope when **at least one** of its vehicles is in scope; only the in-scope vehicles are kept
in ``record_vehicles``, so filters and counts match the scope. A record with no in-scope vehicle is dropped
(see ``build_records``). To keep memory bounded, hand :meth:`ScopeFilter.row_filter` to the parsers: they
then never accumulate out-of-scope rows (and, because the parsed components are not tied to a vehicle,
components that only belonged to out-of-scope rows are not collected either).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from aletheia_data.domain.vehicles import MODEL_YEAR_MAX, MODEL_YEAR_MIN, canonical_name
from aletheia_data.reference import MakeAliases, MakeDenyList, load_make_aliases, load_make_deny_list

DEFAULT_YEAR_FROM: Final = 2019
DEFAULT_YEAR_TO: Final = 2025
ALL_LIGHT: Final = "all_light"

_Year = Annotated[int, Field(ge=MODEL_YEAR_MIN, le=MODEL_YEAR_MAX)]
_MakeName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class LoadScope(BaseModel):
    """The load scope, matching the ``ingestion_runs.scope`` jsonb.

    ``makes`` is either the string ``"all_light"`` (all passenger-car and light-truck makes, minus the
    deny-list) or a non-empty list of make names. Names are stored in canonical upper case without
    duplicates, so ``["Ford", "Tesla"]`` becomes ``["FORD", "TESLA"]``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    makes: list[_MakeName] | Literal["all_light"] = ALL_LIGHT
    year_from: _Year = DEFAULT_YEAR_FROM
    year_to: _Year = DEFAULT_YEAR_TO

    @field_validator("makes")
    @classmethod
    def _canonical_makes(cls, value: list[str] | str) -> list[str] | str:
        if isinstance(value, str):
            return value
        if not value:
            raise ValueError('makes must be "all_light" or a non-empty list')
        return list(dict.fromkeys(canonical_name(name) for name in value))

    @model_validator(mode="after")
    def _years_ordered(self) -> LoadScope:
        if self.year_from > self.year_to:
            raise ValueError("year_from must not be after year_to")
        return self

    def to_json(self) -> dict[str, object]:
        """The jsonb value stored in ``ingestion_runs.scope``."""
        return self.model_dump(mode="json")


DEFAULT_SCOPE: Final = LoadScope()


class ScopeDecision(StrEnum):
    """Why a vehicle is in or out of scope (the first failing rule wins: year, deny-list, make list)."""

    IN_SCOPE = "in_scope"
    OUT_OF_YEARS = "out_of_years"
    DENIED_MAKE = "denied_make"
    NOT_IN_MAKE_LIST = "not_in_make_list"


@dataclass(slots=True)
class ScopeCounts:
    """Row counts of a :class:`ScopeFilter` used as a parser ``row_filter`` (for the ingestion report)."""

    rows_checked: int = 0
    rows_in_scope: int = 0
    rows_out_of_years: int = 0
    rows_denied_make: int = 0
    rows_not_in_make_list: int = 0

    @property
    def rows_out_of_scope(self) -> int:
        return self.rows_out_of_years + self.rows_denied_make + self.rows_not_in_make_list


class ScopeFilter:
    """Decides whether a vehicle is in scope.

    :meth:`decide` and :meth:`is_in_scope` are pure. :meth:`row_filter` has the parsers' ``RowFilter``
    signature ``(make, model, model_year) -> bool`` and also keeps :attr:`counts`.
    """

    def __init__(
        self,
        scope: LoadScope = DEFAULT_SCOPE,
        *,
        aliases: MakeAliases | None = None,
        deny_list: MakeDenyList | None = None,
    ) -> None:
        self.scope = scope
        self.aliases = aliases if aliases is not None else load_make_aliases()
        self.deny_list = deny_list if deny_list is not None else load_make_deny_list()
        self.counts = ScopeCounts()
        # Alias folding applies to the requested makes as well ("MERCEDES" asks for MERCEDES-BENZ).
        self._requested: frozenset[str] | None = (
            None
            if isinstance(scope.makes, str)
            else frozenset(self.aliases.canonical_make(name) for name in scope.makes)
        )

    def decide(self, make: str, model_year: int) -> ScopeDecision:
        """The scope decision for one vehicle (``make`` is the raw source value)."""
        if not self.scope.year_from <= model_year <= self.scope.year_to:
            return ScopeDecision.OUT_OF_YEARS
        canonical = self.aliases.canonical_make(make)
        if self.deny_list.is_denied_make(canonical) or self.deny_list.is_denied_make(make):
            return ScopeDecision.DENIED_MAKE
        if self._requested is not None and canonical not in self._requested:
            return ScopeDecision.NOT_IN_MAKE_LIST
        return ScopeDecision.IN_SCOPE

    def is_in_scope(self, make: str, model_year: int) -> bool:
        """True if the vehicle is in scope (no counting)."""
        return self.decide(make, model_year) is ScopeDecision.IN_SCOPE

    def row_filter(self, make: str, model: str, model_year: int) -> bool:
        """Parser hook: keep the row when its vehicle is in scope, and count the decision.

        ``model`` is accepted for the hook's signature; the scope does not look at models.
        """
        del model
        decision = self.decide(make, model_year)
        counts = self.counts
        counts.rows_checked += 1
        if decision is ScopeDecision.IN_SCOPE:
            counts.rows_in_scope += 1
        elif decision is ScopeDecision.OUT_OF_YEARS:
            counts.rows_out_of_years += 1
        elif decision is ScopeDecision.DENIED_MAKE:
            counts.rows_denied_make += 1
        else:
            counts.rows_not_in_make_list += 1
        return decision is ScopeDecision.IN_SCOPE
