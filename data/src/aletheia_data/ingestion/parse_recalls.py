"""Parse and validate the NHTSA recall flat file (FR-ING-02, SRS section 6.3, schema decision S-1).

One recall campaign appears on many rows, one per make, model, model year and component.
:func:`parse_recalls` validates every row, deduplicates by campaign number and collects **all** distinct
vehicles and raw component strings of a campaign into one :class:`ParsedRecall` (they become
``record_vehicles`` and ``record_components``). The result is an intermediate, still raw representation;
normalisation, scope, the final ``domain.Recall``, body text and hash are built by later steps.

Decisions
---------
* **Row checks run in this order, and a row gets one reason only:** field count (29), recall type,
  campaign number, make, model, model year, component, report date, defect summary, potentially affected.
* **Recall type is a scope exclusion, not a rejection** (same reasoning as the complaint parser): rows
  whose type is not ``V`` (equipment, child restraints, tires) are counted in
  ``stats.rows_skipped_product_type`` and never reach ``rejected_rows``.
* **Duplicate rows:** the first non-empty value wins, in file order. In the real file the defect,
  consequence, remedy, manufacturer, report date and number of affected units are identical on every row
  of a campaign; only make, model, year and component (and manufacturing dates, which are not used)
  vary. A later row with a differing value is counted in ``stats.conflicting_values``.
* **Text cleaning:** entities decoded and whitespace normalised in every text field (FR-ING-02
  criterion 3). Campaign numbers are upper-cased.
* **Campaign number format** is checked with ``domain.ids.is_campaign_number``. Ten real campaigns of
  December 2021 (``21V00A000`` and so on, including Tesla ``21V00B000``) do not match that pattern and are
  therefore rejected with "invalid campaign number". The pattern in ``domain.ids`` needs widening.

Memory
------
One accumulator per distinct campaign number is kept until the file is read (about 15k campaigns in the
full file, far less when ``row_filter`` is given); everything else streams one line at a time.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

from aletheia_data.domain.ids import is_campaign_number
from aletheia_data.domain.vehicles import canonical_name

from .parse_common import (
    FIELD_MAP,
    RECALL_FIELD_COUNT,
    ParsedVehicle,
    ParseStats,
    ParseStream,
    RejectedRow,
    RowFilter,
    RowRejected,
    SourceFileError,
    clean_text,
    parse_count,
    parse_date,
    parse_model_year,
    read_lines,
    require_text,
)

_F: Final = FIELD_MAP["recall"]
_INT4_MAX: Final = 2**31 - 1  # records.potentially_affected is integer


@dataclass(frozen=True, slots=True)
class ParsedRecall:
    """One recall campaign with everything its rows said, before normalisation."""

    campaign_number: str  # upper case, e.g. "23V456000"
    vehicles: tuple[ParsedVehicle, ...]  # all distinct make / model / year, in order of first appearance
    components: tuple[str, ...]  # all distinct raw NHTSA component strings, in order of first appearance
    manufacturer: str  # "" when the file has none
    report_date: date
    potentially_affected: int | None
    defect_summary: str  # never empty
    consequence: str  # "" when empty
    remedy: str  # "" when empty
    first_row: int  # 1-based line number of the first row of this campaign
    row_count: int  # number of rows merged into this record


@dataclass(frozen=True, slots=True)
class _Row:
    """One validated recall row."""

    campaign_number: str
    vehicle: ParsedVehicle
    component: str
    manufacturer: str
    report_date: date
    potentially_affected: int | None
    defect_summary: str
    consequence: str
    remedy: str


def _parse_row(fields: list[str]) -> _Row:
    """Validate the fields of one vehicle row. Raises :class:`RowRejected` on the first problem."""
    campaign = fields[_F["campaign_number"]].strip().upper()
    if not campaign:
        raise RowRejected("campaign_number", "missing campaign number")
    if not is_campaign_number(campaign):
        raise RowRejected("campaign_number", "invalid campaign number")
    make = require_text(fields[_F["make"]], "make")
    model = require_text(fields[_F["model"]], "model")
    year = parse_model_year(fields[_F["model_year"]])
    component = require_text(fields[_F["component"]], "component")
    report_date = parse_date(fields[_F["report_date"]], "report_date", required=True)
    defect = require_text(fields[_F["defect_summary"]], "defect_summary")
    potentially_affected = parse_count(
        fields[_F["potentially_affected"]], "potentially_affected", maximum=_INT4_MAX
    )
    assert report_date is not None  # required=True never returns None
    return _Row(
        campaign_number=campaign,
        vehicle=ParsedVehicle(make=make, model=model, model_year=year),
        component=component,
        manufacturer=clean_text(fields[_F["manufacturer"]]),
        report_date=report_date,
        potentially_affected=potentially_affected,
        defect_summary=defect,
        consequence=clean_text(fields[_F["consequence"]]),
        remedy=clean_text(fields[_F["remedy"]]),
    )


def _vehicle_key(vehicle: ParsedVehicle) -> tuple[str, str, int]:
    return canonical_name(vehicle.make), canonical_name(vehicle.model), vehicle.model_year


class _Accumulator:
    """Collects the rows of one campaign number."""

    __slots__ = (
        "campaign_number",
        "components",
        "consequence",
        "defect_summary",
        "first_row",
        "manufacturer",
        "potentially_affected",
        "remedy",
        "report_date",
        "row_count",
        "vehicle_keys",
        "vehicles",
    )

    def __init__(self, row_number: int, row: _Row) -> None:
        self.campaign_number = row.campaign_number
        self.first_row = row_number
        self.row_count = 1
        self.vehicles: list[ParsedVehicle] = [row.vehicle]
        self.vehicle_keys: set[tuple[str, str, int]] = {_vehicle_key(row.vehicle)}
        self.components: dict[str, None] = {row.component: None}
        self.manufacturer = row.manufacturer
        self.report_date = row.report_date
        self.potentially_affected = row.potentially_affected
        self.defect_summary = row.defect_summary
        self.consequence = row.consequence
        self.remedy = row.remedy

    def merge(self, row: _Row) -> int:
        """Add a further row of the same campaign. Returns the number of conflicting values."""
        self.row_count += 1
        key = _vehicle_key(row.vehicle)
        if key not in self.vehicle_keys:
            self.vehicle_keys.add(key)
            self.vehicles.append(row.vehicle)
        self.components.setdefault(row.component, None)
        conflicts = 0
        if row.report_date != self.report_date:
            conflicts += 1
        if row.defect_summary != self.defect_summary:
            conflicts += 1
        if not self.manufacturer:
            self.manufacturer = row.manufacturer
        elif row.manufacturer and row.manufacturer != self.manufacturer:
            conflicts += 1
        if not self.consequence:
            self.consequence = row.consequence
        elif row.consequence and row.consequence != self.consequence:
            conflicts += 1
        if not self.remedy:
            self.remedy = row.remedy
        elif row.remedy and row.remedy != self.remedy:
            conflicts += 1
        if self.potentially_affected is None:
            self.potentially_affected = row.potentially_affected
        elif row.potentially_affected is not None and row.potentially_affected != self.potentially_affected:
            conflicts += 1
        return conflicts

    def build(self) -> ParsedRecall:
        return ParsedRecall(
            campaign_number=self.campaign_number,
            vehicles=tuple(self.vehicles),
            components=tuple(self.components),
            manufacturer=self.manufacturer,
            report_date=self.report_date,
            potentially_affected=self.potentially_affected,
            defect_summary=self.defect_summary,
            consequence=self.consequence,
            remedy=self.remedy,
            first_row=self.first_row,
            row_count=self.row_count,
        )


def parse_recalls(
    path: Path | str,
    *,
    file_name: str | None = None,
    encoding: str = "auto",
    row_filter: RowFilter | None = None,
    on_reject: Callable[[RejectedRow], None] | None = None,
) -> ParseStream[ParsedRecall]:
    """Parse the recall flat file (an unzipped ``.txt`` or a ``.zip`` with one member).

    Returns a single-use stream of :class:`ParsedRecall` (one per campaign number, in order of first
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

    def records() -> Iterator[ParsedRecall]:
        accumulators: dict[str, _Accumulator] = {}
        for number, line in read_lines(source, encoding, stats):
            stats.rows_read += 1
            fields = line.split("\t")
            if len(fields) != RECALL_FIELD_COUNT:
                stats.rows_rejected += 1
                sink(
                    RejectedRow(
                        name, number, None, f"expected {RECALL_FIELD_COUNT} fields, found {len(fields)}"
                    )
                )
                continue
            if fields[_F["recall_type"]].strip().upper() != "V":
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
            existing = accumulators.get(row.campaign_number)
            if existing is None:
                accumulators[row.campaign_number] = _Accumulator(number, row)
            else:
                stats.conflicting_values += existing.merge(row)
        stats.records = len(accumulators)
        stats.vehicles = sum(len(a.vehicles) for a in accumulators.values())
        stats.components = sum(len(a.components) for a in accumulators.values())
        for accumulator in accumulators.values():
            yield accumulator.build()

    return ParseStream(records(), stats, rejected)
