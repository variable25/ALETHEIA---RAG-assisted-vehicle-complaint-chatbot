"""Normalise makes, models, components and dates (FR-ING-03).

Everything here is a pure function of the raw parser output and the two versioned reference files
(``make_aliases_v1.json``, ``component_taxonomy_v1.json``).

Makes and models
----------------
* The **canonical** value is the source value trimmed, whitespace-collapsed and upper-cased
  (``domain.canonical_name``). The make is then folded through the alias table, so ``MERCEDES BENZ`` and
  ``MERCEDES-BENZ`` filter as one make. "FORD" and "Ford" are one make because both canonicalise to FORD.
* The **display** value is title case with a few rules (see :func:`display_model`, :func:`display_make`).
  Display values are for people; filters and the hash use the canonical values.

Components
----------
Every raw component string becomes a ``ComponentRef``: the taxonomy value (``component``) and the
original string (``component_raw``). A string no taxonomy rule matches maps to "Other" and is reported as
unmapped (FR-ING-03 criterion 2).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Final

from aletheia_data.domain.vehicles import ComponentRef, Vehicle, canonical_name
from aletheia_data.reference import (
    ComponentTaxonomy,
    MakeAliases,
    load_component_taxonomy,
    load_make_aliases,
)

from .parse_common import ParsedVehicle

DISPLAY_RULES_VERSION: Final = "d1"
"""Version of the display rules below. It is part of the content-hash tag (``recall-v1.d1``), so any
change to how names are spelled in ``body_text`` is a deliberate, visible re-embed: bump this value in
the same commit as the rule change."""

# Splits an upper-case string into runs of word characters (even indices) and delimiters (odd indices).
_RUNS: Final = re.compile(r"([^\w']+)")

# Three-letter (or shorter) model words that are words, not acronyms: "Fit", "Air", "Rio", not "FIT".
_WORD_LIKE: Final = frozenset(
    {
        "AIR",
        "ALL",
        "CAB",
        "CAR",
        "BUS",
        "ECO",
        "EVO",
        "FE",
        "FIT",
        "ION",
        "IN",
        "LOW",
        "MAX",
        "NEW",
        "ONE",
        "PRO",
        "RIO",
        "ROC",
        "SKY",
        "SUN",
        "VAN",
        "VIC",
    }
)
# Longer all-letter tokens that are acronyms.
_LONG_ACRONYMS: Final = frozenset({"PHEV", "MHEV", "HEV", "AWD", "FWD", "RWD", "SUV", "CUV"})
# Whole-token display spellings (a brand's own capitalisation).
_TOKEN_DISPLAY: Final = {
    "4RUNNER": "4Runner",
    "ECOSPORT": "EcoSport",
    "ESPRINTER": "eSprinter",
    "IPERFORMANCE": "iPerformance",
    "PROMASTER": "ProMaster",
    "TRAILBLAZER": "TrailBlazer",
    "XDRIVE": "xDrive",
}
# BMW drive-train badges that carry a number: "XDRIVE40I" -> "xDrive40i", "SDRIVE30I" -> "sDrive30i".
_DRIVE_BADGE: Final = re.compile(r"^([XS])DRIVE(\d+)([A-Z]*)$")
# Multi-word spellings that the run-by-run rules cannot produce ("E-TRON" -> "e-tron", never "E-Tron").
_PHRASE_DISPLAY: Final = {"E-TRON": "e-tron", "ETRON": "e-tron"}
_PHRASES: Final = re.compile(r"(?<![A-Z0-9])(" + "|".join(map(re.escape, _PHRASE_DISPLAY)) + r")(?![A-Z0-9])")
# Make words that are acronyms in any make name ("Icon EV", "Brinkley RV", "FCA US LLC").
_MAKE_ACRONYMS: Final = frozenset({"EV", "RV", "USA", "UK", "US", "FCA", "LLC"})
# Small words kept lower case inside component titles ("Unknown or Other").
_SMALL_WORDS: Final = frozenset({"AND", "OR", "OF", "ON", "IN", "TO", "FOR", "THE", "A"})


def iso_date(value: date | None) -> str | None:
    """ISO 8601 (``YYYY-MM-DD``) text of a date, or ``None`` (FR-ING-03: dates in ISO 8601).

    The parsers already return ``date`` objects; this is the single place that turns them into text for
    hashing and display.
    """
    return None if value is None else value.isoformat()


def _title_run(run: str, *, acronyms_short: bool) -> str:
    """Display form of one run of word characters of an upper-case string."""
    if not acronyms_short and run in _MAKE_ACRONYMS:
        return run
    special = _TOKEN_DISPLAY.get(run)
    if special is not None:
        return special
    badge = _DRIVE_BADGE.match(run)
    if badge is not None:
        return badge[1].lower() + "Drive" + badge[2] + badge[3].lower()
    if not run or run.isdigit() or any(char.isdigit() for char in run):
        return run  # "150", "RAV4", "XC90", "330I", "3500HD", "4MATIC"
    if acronyms_short and (len(run) <= 3 or run in _LONG_ACRONYMS) and run not in _WORD_LIKE:
        return run  # "RX", "CR", "V", "GLE", "XLT", "PHEV"
    return run[0] + run[1:].lower()


def _title_words(text: str, *, acronyms_short: bool) -> str:
    parts = _RUNS.split(text)
    return "".join(
        part if index % 2 else _title_run(part, acronyms_short=acronyms_short)
        for index, part in enumerate(parts)
    )


def _title(text: str, *, acronyms_short: bool) -> str:
    chunks = _PHRASES.split(text)  # odd indices are the matched phrases
    return "".join(
        _PHRASE_DISPLAY[chunk] if index % 2 else _title_words(chunk, acronyms_short=acronyms_short)
        for index, chunk in enumerate(chunks)
    )


def display_model(canonical_model: str) -> str:
    """Display form of a canonical (upper-case) model.

    Words of up to three letters are acronyms and stay upper case (``RX``, ``GLE``, ``XLT``, ``CR-V``,
    ``F-150``), apart from a short list of real words (``Fit``, ``Air``). Tokens with digits stay as they
    are (``RAV4``, ``XC90``, ``3500HD``). Longer words are title cased (``Grand Cherokee L``,
    ``Silverado 1500``, ``Model 3``). A few brand spellings are fixed (``4Runner``, ``ProMaster``).
    """
    return _title(canonical_model, acronyms_short=True)


def display_make(canonical_make: str, aliases: MakeAliases | None = None) -> str:
    """Display form of a canonical make: the alias table's spelling if it has one (``BMW``, ``GMC``,
    ``McLaren``), otherwise plain title case (``Ford``, ``Land Rover``, ``Mercedes-Benz``)."""
    if aliases is not None:
        override = aliases.display_override(canonical_make)
        if override is not None:
            return override
    return _title(canonical_make, acronyms_short=False)


def display_component_text(raw: str) -> str:
    """Readable form of an NHTSA component string for titles: title case, small words in lower case,
    text in parentheses untouched (``ELECTRONIC STABILITY CONTROL (ESC)``).
    """
    chunks = re.split(r"(\([^)]*\))", raw)
    out: list[str] = []
    for index, chunk in enumerate(chunks):
        if index % 2:
            out.append(chunk)
            continue
        parts = _RUNS.split(chunk.upper())
        for position, part in enumerate(parts):
            if position % 2 or not part:
                out.append(part)
            elif part in _SMALL_WORDS and (out or position):
                out.append(part.lower())
            else:
                out.append(part[0] + part[1:].lower())
    return "".join(out)


@dataclass(frozen=True, slots=True)
class NormalisedComponents:
    """Result of mapping the raw components of one record.

    ``refs`` is sorted by raw string. ``unmapped`` lists the raw strings no taxonomy rule matched
    (they map to "Other" in ``refs`` and are counted in the ingestion report).
    """

    refs: tuple[ComponentRef, ...]
    unmapped: tuple[str, ...]


class Normaliser:
    """Applies the make alias table and the component taxonomy."""

    def __init__(self, aliases: MakeAliases, taxonomy: ComponentTaxonomy) -> None:
        self.aliases = aliases
        self.taxonomy = taxonomy

    @classmethod
    def from_reference(cls) -> Normaliser:
        """A normaliser using the reference files of ``data/reference`` (or ALETHEIA_REFERENCE_DIR)."""
        return cls(load_make_aliases(), load_component_taxonomy())

    def canonical_make(self, raw_make: str) -> str:
        """Canonical make of a source value (upper case, whitespace collapsed, alias folded)."""
        return self.aliases.canonical_make(raw_make)

    def vehicle(self, raw: ParsedVehicle) -> Vehicle:
        """Canonical and display values of one raw vehicle."""
        make = self.canonical_make(raw.make)
        model = canonical_name(raw.model)
        return Vehicle(
            make=make,
            make_display=display_make(make, self.aliases),
            model=model,
            model_display=display_model(model),
            model_year=raw.model_year,
        )

    def vehicles(self, raws: Iterable[ParsedVehicle]) -> list[Vehicle]:
        """Normalise and de-duplicate vehicles (two spellings of one make fold into one vehicle), sorted
        by (make, model, year) so the result does not depend on row order."""
        unique: dict[tuple[str, str, int], Vehicle] = {}
        for raw in raws:
            vehicle = self.vehicle(raw)
            unique.setdefault((vehicle.make, vehicle.model, vehicle.model_year), vehicle)
        return [unique[key] for key in sorted(unique)]

    def components(self, raws: Iterable[str]) -> NormalisedComponents:
        """Map raw component strings to taxonomy values; duplicates are dropped, the result is sorted."""
        refs: list[ComponentRef] = []
        unmapped: list[str] = []
        for raw in sorted(set(raws)):
            if self.taxonomy.map_component_strict(raw) is None:
                unmapped.append(raw)
            refs.append(ComponentRef(component=self.taxonomy.map_component(raw), component_raw=raw))
        return NormalisedComponents(refs=tuple(refs), unmapped=tuple(unmapped))
