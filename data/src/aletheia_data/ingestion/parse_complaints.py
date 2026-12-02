"""Parse and validate the NHTSA complaint flat files (FR-ING-02, SRS section 6.3).

One complaint appears on several rows, one per component. :func:`parse_complaints` validates every row,
deduplicates by ODI number and collects all distinct vehicles and raw component strings of an ODI number
into one :class:`ParsedComplaint`. The result is an intermediate, still raw representation: makes and
models keep their source spelling, components are the original NHTSA strings, and no body text, vehicle
summary or hash exists yet. Normalisation, scope, PII scrubbing and the final ``domain.Complaint`` are
built by later steps.

Decisions
---------
* **Row checks run in this order, and a row gets one reason only:** field count (51), product type,
  ODI number, make, model, model year, component, narrative, complaint date, incident date, crash, fire,
  injuries, deaths.
* **Product type is a scope exclusion, not a rejection.** FR-ING-04 lists "product type vehicle" in the
  load scope and the ingestion activity diagram skips out-of-scope rows without reporting them as
  invalid, so rows whose product type is not ``V`` (tires, equipment, child restraints) are counted in
  ``stats.rows_skipped_product_type`` and never appear in ``rejected_rows``. The check runs before the
  field validation so out-of-scope rows do not produce rejections.
* **Duplicate rows:** the first non-empty value wins and the result is deterministic (file order).
  Vehicles and raw components are collected as ordered sets (first appearance; vehicles are compared
  case-insensitively). A later row with a differing value for a scalar field is counted in
  ``stats.conflicting_values``. In the real data only the component differs between the rows of one
  ODI number.
* **Text cleaning:** HTML entities are decoded and whitespace is normalised in every text field
  (FR-ING-02 criterion 3, see :func:`~aletheia_data.ingestion.parse_common.clean_text`).

Memory
------
Deduplication needs every row of an ODI number, so the parser keeps one accumulator per distinct ODI
number until the file is read, then yields the records in order of first appearance. That is about
200k records (narratives dominate, roughly 650 characters each) for a five-year file, a few hundred MB
at most. The 2015-2019 file is the largest; pass ``row_filter`` (the load scope) to avoid accumulating
rows that will be discarded anyway. Everything else streams one line at a time. A 200 MB file parses in
well under a minute, far inside the 60 minute full-load budget (NFR-PERF-05).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

from aletheia_data.domain.ids import is_odi_number
from aletheia_data.domain.vehicles import canonical_name

from .parse_common import (
    COMPLAINT_FIELD_COUNT,
    FIELD_MAP,
    ParsedVehicle,
    ParseStats,
    ParseStream,
    RejectedRow,
    RowFilter,
    RowRejected,
    SourceFileError,
    parse_count,
    parse_date,
    parse_flag,
    parse_model_year,
    read_lines,
    require_text,
)

_F: Final = FIELD_MAP["complaint"]
_SMALLINT_MAX: Final = 2**15 - 1  # records.injuries / records.deaths are smallint


@dataclass(frozen=True, slots=True)
class ParsedComplaint:
    """One complaint (ODI number) with everything its rows said, before normalisation."""

    odi_number: str
    vehicles: tuple[ParsedVehicle, ...]
    components: tuple[str, ...]  # raw NHTSA component strings, cleaned, in order of first appearance
    narrative: str  # entities decoded, whitespace normalised; never empty
    complaint_date: date
    incident_date: date | None
    crash: bool
    fire: bool
    injuries: int
    deaths: int
    first_row: int  # 1-based line number of the first row of this ODI number
    row_count: int  # number of rows merged into this record


@dataclass(frozen=True, slots=True)
class _Row:
    """One validated complaint row."""

    odi_number: str
    vehicle: ParsedVehicle
    component: str
    narrative: str
    complaint_date: date
    incident_date: date | None
    crash: bool
    fire: bool
    injuries: int
    deaths: int


def _parse_row(fields: list[str]) -> _Row:
    """Validate the fields of one vehicle row. Raises :class:`RowRejected` on the first problem."""
    odi = fields[_F["odi_number"]].strip()
    if not odi:
        raise RowRejected("odi_number", "missing ODI number")
    if not is_odi_number(odi):
        raise RowRejected("odi_number", "invalid ODI number")
    make = require_text(fields[_F["make"]], "make")
    model = require_text(fields[_F["model"]], "model")
    year = parse_model_year(fields[_F["model_year"]])
    component = require_text(fields[_F["component"]], "component")
    narrative = require_text(fields[_F["narrative"]], "narrative")
    complaint_date = parse_date(fields[_F["complaint_date"]], "complaint_date", required=True)
    incident_date = parse_date(fields[_F["incident_date"]], "incident_date", required=False)
    crash = parse_flag(fields[_F["crash"]], "crash")
    fire = parse_flag(fields[_F["fire"]], "fire")
    injuries = parse_count(fields[_F["injuries"]], "injuries", maximum=_SMALLINT_MAX)
    deaths = parse_count(fields[_F["deaths"]], "deaths", maximum=_SMALLINT_MAX)
    assert complaint_date is not None  # required=True never returns None
    return _Row(
        odi_number=odi,
        vehicle=ParsedVehicle(make=make, model=model, model_year=year),
        component=component,
        narrative=narrative,
        complaint_date=complaint_date,
        incident_date=incident_date,
        crash=crash,
        fire=fire,
        injuries=injuries or 0,
        deaths=deaths or 0,
    )


class _Accumulator:
    """Collects the rows of one ODI number."""

    __slots__ = (
        "complaint_date",
        "components",
        "crash",
        "deaths",
        "fire",
        "first_row",
        "incident_date",
        "injuries",
        "narrative",
        "odi_number",
        "row_count",
        "vehicle_keys",
        "vehicles",
    )

    def __init__(self, row_number: int, row: _Row) -> None:
        self.odi_number = row.odi_number
        self.first_row = row_number
        self.row_count = 1
        self.vehicles: list[ParsedVehicle] = [row.vehicle]
        self.vehicle_keys: set[tuple[str, str, int]] = {_vehicle_key(row.vehicle)}
        self.components: dict[str, None] = {row.component: None}
        self.narrative = row.narrative
        self.complaint_date = row.complaint_date
        self.incident_date = row.incident_date
        self.crash = row.crash
        self.fire = row.fire
        self.injuries = row.injuries
        self.deaths = row.deaths

    def merge(self, row: _Row) -> int:
        """Add a further row of the same ODI number. Returns the number of conflicting values."""
        self.row_count += 1
        key = _vehicle_key(row.vehicle)
        if key not in self.vehicle_keys:
            self.vehicle_keys.add(key)
            self.vehicles.append(row.vehicle)
        self.components.setdefault(row.component, None)
        conflicts = 0
        if row.narrative != self.narrative:
            conflicts += 1
        if row.complaint_date != self.complaint_date:
            conflicts += 1
        if self.incident_date is None:
            self.incident_date = row.incident_date
        elif row.incident_date is not None and row.incident_date != self.incident_date:
            conflicts += 1
        if (row.crash, row.fire, row.injuries, row.deaths) != (
            self.crash,
            self.fire,
            self.injuries,
            self.deaths,
        ):
            conflicts += 1
        return conflicts

    def build(self) -> ParsedComplaint:
        return ParsedComplaint(
            odi_number=self.odi_number,
            vehicles=tuple(self.vehicles),
            components=tuple(self.components),
            narrative=self.narrative,
            complaint_date=self.complaint_date,
            incident_date=self.incident_date,
            crash=self.crash,
            fire=self.fire,
            injuries=self.injuries,
            deaths=self.deaths,
            first_row=self.first_row,
            row_count=self.row_count,
        )


def _vehicle_key(vehicle: ParsedVehicle) -> tuple[str, str, int]:
    return canonical_name(vehicle.make), canonical_name(vehicle.model), vehicle.model_year


def parse_complaints(
    path: Path | str,
    *,
    file_name: str | None = None,
    encoding: str = "auto",
    row_filter: RowFilter | None = None,
    on_reject: Callable[[RejectedRow], None] | None = None,
) -> ParseStream[ParsedComplaint]:
    """Parse a complaint flat file (an unzipped ``.txt`` or a ``.zip`` with one member).

    Returns a single-use stream of :class:`ParsedComplaint` (one per ODI number, in order of first
    appearance). ``stream.stats`` and ``stream.rejected`` are final after the stream is exhausted, or call
    ``stream.collect()``. ``file_name`` defaults to the name of ``path`` and is the value reported in
    rejections. A missing path raises :class:`SourceFileError` immediately; everything else (corrupt or
    empty file, read errors) is lazy and raises the same error while the stream is consumed. See the
    module docstring for the rules and :mod:`aletheia_data.ingestion.parse_common` for the encoding
    handling.
    """
    source = Path(path)
    if not source.is_file():
        raise SourceFileError(f"not a file: {source}")
    name = file_name or source.name
    stats = ParseStats()
    rejected: list[RejectedRow] = []
    sink = on_reject or rejected.append

    def records() -> Iterator[ParsedComplaint]:
        accumulators: dict[str, _Accumulator] = {}
        for number, line in read_lines(source, encoding, stats):
            stats.rows_read += 1
            fields = line.split("\t")
            if len(fields) != COMPLAINT_FIELD_COUNT:
                stats.rows_rejected += 1
                sink(
                    RejectedRow(
                        name, number, None, f"expected {COMPLAINT_FIELD_COUNT} fields, found {len(fields)}"
                    )
                )
                continue
            if fields[_F["product_type"]].strip().upper() != "V":
                stats.rows_skipped_product_type += 1
                continue
            try:
                row = _parse_row(fields)
            except RowRejected as exc:
                stats.rows_rejected += 1
                sink(RejectedRow(name, number, exc.field, exc.reason))
                continue
            vehicle = row.vehicle
            if row_filter is not None and not row_filter(vehicle.make, vehicle.model, vehicle.model_year):
                stats.rows_skipped_filter += 1
                continue
            stats.rows_accepted += 1
            existing = accumulators.get(row.odi_number)
            if existing is None:
                accumulators[row.odi_number] = _Accumulator(number, row)
            else:
                stats.conflicting_values += existing.merge(row)
        stats.records = len(accumulators)
        stats.vehicles = sum(len(a.vehicles) for a in accumulators.values())
        stats.components = sum(len(a.components) for a in accumulators.values())
        for accumulator in accumulators.values():
            yield accumulator.build()

    return ParseStream(records(), stats, rejected)
