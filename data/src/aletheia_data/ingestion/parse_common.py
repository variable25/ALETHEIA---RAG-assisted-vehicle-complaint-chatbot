"""Shared reader, row-level helpers and result types for the NHTSA flat-file parsers (FR-ING-02).

Both NHTSA files are tab-separated text with **no header row** and **no quoting** (a ``"`` is an
ordinary character, so the ``csv`` module must not be used). This module provides:

* :func:`read_lines`: a streaming line reader over an unzipped file or a ``.zip`` (single member, read
  through ``zipfile`` without extracting to disk);
* small cleaning and validation helpers shared by the complaint and recall parsers;
* the result types: :class:`RejectedRow` (one row of ``rejected_rows``), :class:`ParseStats` and
  :class:`ParseStream` (a single-use iterator of parsed records that also carries the rejections and
  the counts for the ingestion report).

Field positions are in :data:`FIELD_MAP`.

Encoding
--------
The project documentation says the files are Latin-1. The files measured on 2026-12-02 are valid UTF-8
(every line of the 2025-2026 complaint file and of the recall file decodes as UTF-8, and about a
quarter of the lines contain multi-byte characters such as typographic apostrophes). Reading UTF-8 as
Latin-1 would silently store mojibake, so the default ``encoding="auto"`` decodes **each line** as strict
UTF-8 first and falls back to Windows-1252, then Latin-1, for lines that are not valid UTF-8. A genuine
Latin-1 file therefore still decodes correctly and no line can ever raise. Pass ``encoding="latin-1"``
(or any codec name) to force one codec for every line.
"""

from __future__ import annotations

import html
import zipfile
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import IO, Final, Self

from aletheia_data.domain.vehicles import MODEL_YEAR_MAX, MODEL_YEAR_MIN

# --------------------------------------------------------------------------------------------------
# Field map
# --------------------------------------------------------------------------------------------------

# 0-based positions of the fields the parsers use. Source: NHTSA flat-file layout documents
# https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt (51 fields, last updated 2026-04-30) and
# https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt (29 fields, last updated 2025-05). Those documents number
# fields from 1, so layout field N is position N - 1 here. The positions marked (doc) are confirmed by
# docs/data-measurement.md; the others were taken from the layout documents and checked against the real
# files on 2026-12-02.
FIELD_MAP: Final[dict[str, dict[str, int]]] = {
    "complaint": {
        "odi_number": 1,  # ODINO, repeated once per component (doc)
        "make": 3,  # MAKETXT (doc)
        "model": 4,  # MODELTXT (doc)
        "model_year": 5,  # YEARTXT, 9999 when unknown (doc)
        "crash": 6,  # CRASH, Y / N
        "incident_date": 7,  # FAILDATE, YYYYMMDD, may be empty
        "fire": 8,  # FIRE, Y / N
        "injuries": 9,  # INJURED, count
        "deaths": 10,  # DEATHS, count
        "component": 11,  # COMPDESC (doc)
        "complaint_date": 16,  # LDATE, date NHTSA received the complaint, YYYYMMDD
        "narrative": 19,  # CDESCR (doc)
        "product_type": 45,  # PROD_TYPE: V vehicle, T tire, E equipment, C child restraint (doc)
    },
    "recall": {
        "campaign_number": 1,  # CAMPNO, repeated once per make / model / year / component (doc)
        "make": 2,  # MAKETXT (doc)
        "model": 3,  # MODELTXT (doc)
        "model_year": 4,  # YEARTXT, 9999 when unknown (doc)
        "component": 6,  # COMPNAME (doc)
        "manufacturer": 7,  # MFGNAME, filer of the Part 573 report
        "recall_type": 10,  # RCLTYPECD: V vehicle, E equipment, C child restraint, T tire (doc)
        "potentially_affected": 11,  # POTAFF, number of units, may be empty
        "report_date": 15,  # RCDATE, Part 573 report received date, YYYYMMDD
        "defect_summary": 19,  # DESC_DEFECT (doc)
        "consequence": 20,  # CONEQUENCE_DEFECT (doc)
        "remedy": 21,  # CORRECTIVE_ACTION (doc)
    },
}

COMPLAINT_FIELD_COUNT: Final = 51
RECALL_FIELD_COUNT: Final = 29

_BOM: Final = b"\xef\xbb\xbf"
_LINE_END: Final = b"\r\n"

# --------------------------------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RejectedRow:
    """One row that failed validation; maps one to one onto a ``rejected_rows`` row.

    ``row_number`` is the 1-based physical line number in the file (blank lines count), so it points at
    the line in the source. ``field`` is the logical field name (a key of :data:`FIELD_MAP`) or ``None``
    when the whole row is at fault (for example a wrong field count).
    """

    file_name: str
    row_number: int
    field: str | None
    reason: str


class RowRejected(Exception):
    """Raised by the row validators; the parser turns it into a :class:`RejectedRow`."""

    def __init__(self, field: str | None, reason: str) -> None:
        super().__init__(f"{field}: {reason}" if field else reason)
        self.field = field
        self.reason = reason


class SourceFileError(ValueError):
    """The input path is not a readable flat file (missing, or a zip without exactly one file)."""


@dataclass(slots=True)
class ParseStats:
    """Counts for the ingestion report. Final once the stream is exhausted.

    ``rows_read = rows_accepted + rows_rejected + rows_skipped_product_type + rows_skipped_filter``.
    Blank lines are not rows and are counted separately in ``blank_lines``.
    """

    rows_read: int = 0
    rows_accepted: int = 0
    rows_rejected: int = 0
    rows_skipped_product_type: int = 0  # not a vehicle (tire, equipment, child restraint): out of scope
    rows_skipped_filter: int = 0  # dropped by the caller-supplied ``row_filter``
    blank_lines: int = 0
    fallback_decoded_lines: int = 0  # lines that were not valid UTF-8 and were decoded as cp1252/Latin-1
    records: int = 0  # distinct complaints (ODI numbers) or recalls (campaign numbers)
    vehicles: int = 0  # sum over records of each record's distinct (make, model, year) count
    components: int = 0  # sum over records of each record's distinct raw component count
    conflicting_values: int = 0  # rows whose value differed from the first non-empty one already kept

    def rows_balance(self) -> bool:
        """True when every row read is accounted for exactly once."""
        return self.rows_read == (
            self.rows_accepted
            + self.rows_rejected
            + self.rows_skipped_product_type
            + self.rows_skipped_filter
        )


@dataclass(frozen=True, slots=True)
class ParsedVehicle:
    """A raw (make, model, model year) as it appears in the file, cleaned but not normalised."""

    make: str
    model: str
    model_year: int


@dataclass(frozen=True, slots=True)
class ParseResult[T]:
    """Everything a parse produced, fully in memory (convenience for small files and tests)."""

    records: list[T]
    rejected: list[RejectedRow]
    stats: ParseStats


class ParseStream[T]:
    """A single-use iterator of parsed records plus the rejections and counts collected on the way.

    The source is read lazily on the first ``next()``. Deduplication needs every row of an ID, so the
    stream reads the whole file first and then yields the records in order of first appearance;
    afterwards ``stats`` and ``rejected`` are final. Rejections go to ``rejected`` unless an
    ``on_reject`` callback was given, in which case they are passed to it instead (and ``rejected`` stays
    empty), so a caller can write them to the database as they occur.
    """

    def __init__(
        self,
        records: Iterator[T],
        stats: ParseStats,
        rejected: list[RejectedRow],
    ) -> None:
        self._records = records
        self.stats = stats
        self.rejected = rejected
        self._started = False

    def __iter__(self) -> Self:
        if self._started:
            raise RuntimeError("a ParseStream can only be iterated once; parse the file again")
        self._started = True
        return self

    def __next__(self) -> T:
        return next(self._records)

    def collect(self) -> ParseResult[T]:
        """Consume the stream and return records, rejections and stats together."""
        records = list(self)
        return ParseResult(records=records, rejected=self.rejected, stats=self.stats)


# --------------------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------------------


def decode_line(raw: bytes, encoding: str, stats: ParseStats) -> str:
    """Decode one line (without its line ending). ``encoding="auto"`` is described in the module docs."""
    if encoding != "auto":
        return raw.decode(encoding, errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        stats.fallback_decoded_lines += 1
        try:
            return raw.decode("cp1252")
        except UnicodeDecodeError:
            return raw.decode("latin-1")


_READ_ERRORS: Final = (zipfile.BadZipFile, zlib.error, OSError, EOFError, NotImplementedError)


@contextmanager
def open_source(path: Path) -> Iterator[IO[bytes]]:
    """Open ``path`` for binary, line by line reading; closes everything on exit.

    A zip archive is read through ``zipfile`` (nothing is extracted to disk) and must contain exactly one
    file. A file counts as a zip when its name ends in ``.zip`` or it starts with ``PK``; if it then cannot
    be opened as a zip (truncated, corrupt) :class:`SourceFileError` ("not a valid zip") is raised.
    """
    if not path.is_file():
        raise SourceFileError(f"not a file: {path}")
    try:
        with path.open("rb") as probe:
            magic = probe.read(2)
    except OSError as exc:
        raise SourceFileError(f"cannot read {path}: {exc}") from exc
    if path.name.lower().endswith(".zip") or magic == b"PK":
        try:
            archive = zipfile.ZipFile(path)
        except _READ_ERRORS as exc:
            raise SourceFileError(f"not a valid zip: {path.name} ({exc})") from exc
        with archive:
            members = [m for m in archive.infolist() if not m.is_dir()]
            if len(members) != 1:
                raise SourceFileError(
                    f"{path.name}: expected exactly one file in the zip, found {len(members)}"
                )
            try:
                member = archive.open(members[0])
            except _READ_ERRORS as exc:
                raise SourceFileError(f"not a valid zip: {path.name} ({exc})") from exc
            with member:
                yield member
    else:
        with path.open("rb") as handle:
            yield handle


def read_lines(path: Path, encoding: str, stats: ParseStats) -> Iterator[tuple[int, str]]:
    """Yield ``(row_number, text)`` for every non-blank line of the file, one line at a time.

        ``row_number`` is the 1-based physical line number. The line ending (``
    `` or ``

    ``; the recall
        file uses ``

    ``) is removed; nothing else is trimmed, so trailing empty fields keep their tabs.
        Blank lines are skipped and counted in ``stats.blank_lines``. Memory use is one line.

        Raises :class:`SourceFileError` when the source is not readable: a corrupt or truncated zip or a read
        error, also in the middle of the stream, and a file without any data row (empty or only blank lines).
    """
    yielded = False
    with open_source(path) as stream:
        try:
            for number, raw in enumerate(stream, start=1):
                if number == 1 and raw.startswith(_BOM):
                    raw = raw[len(_BOM) :]
                text = decode_line(raw.rstrip(_LINE_END), encoding, stats)
                if not text.strip():
                    stats.blank_lines += 1
                    continue
                yielded = True
                yield number, text
        except _READ_ERRORS as exc:
            raise SourceFileError(f"cannot read {path.name}: {exc}") from exc
    if not yielded:
        raise SourceFileError(f"{path.name}: file has no data rows")


# --------------------------------------------------------------------------------------------------
# Cleaning and field validation
# --------------------------------------------------------------------------------------------------


def clean_text(value: str) -> str:
    """Decode HTML entities and normalise whitespace (FR-ING-02 criterion 3).

    ``&amp;`` becomes ``&``, ``&#8195;`` becomes an em space and, like every other run of Unicode
    whitespace (tabs, no-break spaces, line breaks), is then collapsed to a single space; leading and
    trailing whitespace is removed. Applied to every text field, including make, model and component.
    Order matters: entities are decoded first so that entity-encoded spaces are collapsed too.
    """
    return " ".join(html.unescape(value).split())


def parse_model_year(raw: str) -> int:
    """Parse a model year. Raises :class:`RowRejected` (field ``model_year``) when missing, not an
    integer, or outside 1950 to 2100 (the schema CHECK; 9999, NHTSA's "unknown", is out of range)."""
    text = raw.strip()
    if not text:
        raise RowRejected("model_year", "missing model year")
    if not (text.isascii() and text.isdigit()):
        raise RowRejected("model_year", "model year is not an integer")
    year = int(text)
    if not MODEL_YEAR_MIN <= year <= MODEL_YEAR_MAX:
        raise RowRejected("model_year", "model year out of range")
    return year


def parse_date(raw: str, field: str, *, required: bool) -> date | None:
    """Parse a ``YYYYMMDD`` date. An empty value is ``None`` when optional and a rejection when required;
    anything that is not a real calendar date is a rejection (reason "unparseable date")."""
    text = raw.strip()
    if not text:
        if required:
            raise RowRejected(field, f"missing {field.replace('_', ' ')}")
        return None
    if len(text) != 8 or not (text.isascii() and text.isdigit()):
        raise RowRejected(field, "unparseable date")
    try:
        return datetime.strptime(text, "%Y%m%d").date()
    except ValueError:
        raise RowRejected(field, "unparseable date") from None


def parse_flag(raw: str, field: str) -> bool:
    """Parse a ``Y`` / ``N`` flag; an empty value is ``N`` (the layout document says blanks mean no)."""
    text = raw.strip().upper()
    if text in ("", "N"):
        return False
    if text == "Y":
        return True
    raise RowRejected(field, "expected Y or N")


def parse_count(raw: str, field: str, *, maximum: int) -> int | None:
    """Parse a non-negative integer count; empty is ``None``; negative, non-numeric or above ``maximum``
    (the target column's range) is a rejection."""
    text = raw.strip()
    if not text:
        return None
    if not (text.isascii() and text.isdigit()):
        raise RowRejected(field, "not a non-negative integer")
    value = int(text)
    if value > maximum:
        raise RowRejected(field, "number out of range")
    return value


def require_text(raw: str, field: str) -> str:
    """Clean a required text field; an empty result is a rejection (reason "missing <field>")."""
    value = clean_text(raw)
    if not value:
        raise RowRejected(field, f"missing {field.replace('_', ' ')}")
    return value


RowFilter = Callable[[str, str, int], bool]
"""Optional hook ``(make, model, model_year) -> keep`` passed to the parsers. Rows (already validated)
for which it returns False are not accumulated and are counted in ``ParseStats.rows_skipped_filter``.
It lets the load-scope step (FR-ING-04) bound memory without this module knowing the scope."""
