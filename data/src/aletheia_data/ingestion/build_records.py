"""Build the final ``domain.Recall`` / ``domain.Complaint`` from parsed records (FR-ING-03, FR-ING-04,
FR-ING-11).

Input is a ``ParsedRecall`` / ``ParsedComplaint`` (raw vehicles and components, see the parsers) plus the
provenance of the file. Output is a validated domain record with:

* **vehicles**: normalised (canonical + display), restricted to the in-scope vehicles, sorted;
* **components**: taxonomy value + raw string, sorted by raw string;
* **title**, **vehicle_summary**, **body_text** and **content_hash** as described below.

Decisions
---------
**Scope at record level.** A record is kept when at least one vehicle is in scope, and only the in-scope
vehicles are stored in ``record_vehicles`` so filters and counts match the scope. A record without an
in-scope vehicle is dropped and counted in ``BuildStats.records_out_of_scope``.

**Determinism.** Vehicles and components are sorted, so the output (text, hash, titles) does not depend on
the order of the rows in the file.

**Titles** (at most 120 characters, ``…`` when cut). They use the *raw* first component segment, never the
taxonomy value, so a mapping change cannot change them (they are part of ``body_text``):

* recall: ``Recall 23V456000: Electrical System`` (up to two distinct first segments, then ``+N more``);
* complaint: ``Ford F-150 2021: Engine`` (the vehicle summary instead of the single vehicle when the
  complaint names several vehicles).

**Body text** is a fixed template of labelled lines joined with ``\\n`` (empty sections are omitted)::

    Recall 23V456000: Electrical System          <- title
    Vehicles: Tesla Model 3, Model Y · 2022      <- vehicle_summary
    Components: ELECTRICAL SYSTEM:SOFTWARE       <- raw component strings, "; " separated
    Defect: ...
    Consequence: ...
    Remedy: ...

    Ford F-150 2021: Engine
    Vehicles: Ford F-150 · 2021
    Components: ENGINE; POWER TRAIN
    Reported: crash; fire; 2 injuries; 1 death   <- only when something is reported
    Narrative: <narrative, verbatim after scrubbing>

The text holds the vehicle names and raw component strings (so full-text and vector search can match
"Tesla" or "air bags") but **never the taxonomy value**: changing the component mapping file changes
``record_components.component`` only, not ``body_text`` or ``content_hash``, so nothing is re-embedded
(FR-ING-03 criterion 3). Changing the *alias table* or the display rules can change the vehicle line
and so the text; that is a real text change.

**Content hash** (FR-ING-05 groundwork) is ``make_content_hash(body_text, *key_fields)``. The key fields are
every stored value that is not already in the text and does not depend on the taxonomy: a format tag (layout
version plus display-rules version, e.g. ``recall-v1.d1``, so a display change is a visible re-embed), the
source ID, ISO dates, crash, fire, injuries, deaths, manufacturer, units affected, and the sorted canonical
vehicle keys and raw component strings. The hash therefore changes whenever the stored record would
change, which is what "unchanged" means for the report; it does not depend on display values or on the
taxonomy. Re-embedding is only needed when ``body_text`` itself changed (see the report's open points).

**PII.** The scrubber (``scrub.PiiScrubber`` unless a hook is passed) is called on every free-text field
before anything is built (DATA-06); its running count is ``BuildStats.pii_replacements``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final
from uuid import UUID

from pydantic import ValidationError

from aletheia_data.domain.ids import complaint_id, make_content_hash, recall_id
from aletheia_data.domain.records import Complaint, Recall
from aletheia_data.domain.vehicles import Vehicle, compute_vehicle_summary

from .normalise import DISPLAY_RULES_VERSION, Normaliser, display_component_text, iso_date
from .parse_common import ParsedVehicle, RejectedRow
from .parse_complaints import ParsedComplaint
from .parse_recalls import ParsedRecall
from .scope import ScopeFilter
from .scrub import PiiScrubber, Scrubber

TITLE_MAX_LENGTH: Final = 120
TITLE_MAX_COMPONENTS: Final = 2
NARRATIVE_LABEL: Final = "Narrative: "
"""Label that starts the complaint narrative inside ``body_text`` (the chunker can split after it)."""

_ELLIPSIS: Final = chr(0x2026)
_RECALL_HASH_TAG: Final = f"recall-v1.{DISPLAY_RULES_VERSION}"
_COMPLAINT_HASH_TAG: Final = f"complaint-v1.{DISPLAY_RULES_VERSION}"
"""Hash tags: record layout version, then the display-rules version (``normalise.DISPLAY_RULES_VERSION``).
A change to either re-hashes every record, so it is a deliberate, visible re-embed."""


@dataclass(frozen=True, slots=True)
class Provenance:
    """Where a batch of records came from (FR-ING-11): the file, its download time and the run."""

    source_file: str
    retrieved_at: datetime
    run_id: UUID


@dataclass(slots=True)
class BuildStats:
    """Counts and lists for the ingestion report.

    ``records_in = records_built + records_out_of_scope + records_invalid``.
    ``unmapped_components`` counts, per raw component string no taxonomy rule matched, the records that
    carry it. ``rejected`` holds records that failed the domain validation (should stay empty because the
    parsers validate the same rules).
    """

    records_in: int = 0
    records_built: int = 0
    records_out_of_scope: int = 0
    records_invalid: int = 0
    vehicles_dropped: int = 0
    pii_replacements: int = 0
    unmapped_components: Counter[str] = field(default_factory=lambda: Counter[str]())
    rejected: list[RejectedRow] = field(default_factory=lambda: [])

    def balanced(self) -> bool:
        """True when every record read is accounted for exactly once."""
        return self.records_in == self.records_built + self.records_out_of_scope + self.records_invalid

    def unmapped_report(self) -> list[tuple[str, int]]:
        """Unmapped raw component strings with their record counts: most frequent first, ties by name."""
        return sorted(self.unmapped_components.items(), key=lambda item: (-item[1], item[0]))


# --------------------------------------------------------------------------------------------------
# Text pieces
# --------------------------------------------------------------------------------------------------


def _truncate(text: str) -> str:
    if len(text) <= TITLE_MAX_LENGTH:
        return text
    return text[: TITLE_MAX_LENGTH - 1].rstrip() + _ELLIPSIS


def components_title_part(raw_components: Iterable[str]) -> str:
    """Readable list of the distinct first segments of the raw components (``Engine, Power Train +1``)."""
    firsts: list[str] = []
    for raw in sorted(set(raw_components)):
        first = raw.split(":", 1)[0].strip()
        text = display_component_text(first) if first else ""
        if text and text not in firsts:
            firsts.append(text)
    shown = ", ".join(firsts[:TITLE_MAX_COMPONENTS])
    extra = len(firsts) - TITLE_MAX_COMPONENTS
    return f"{shown} +{extra} more" if extra > 0 else shown


def recall_title(campaign: str, raw_components: Iterable[str]) -> str:
    """``Recall <campaign>: <components>``."""
    return _truncate(f"Recall {campaign}: {components_title_part(raw_components)}")


def complaint_title(vehicles: list[Vehicle], vehicle_summary: str, raw_components: Iterable[str]) -> str:
    """``<Make> <Model> <Year>: <components>``; the vehicle summary when there are several vehicles."""
    if len(vehicles) == 1:
        only = vehicles[0]
        vehicle_part = f"{only.make_display} {only.model_display} {only.model_year}"
    else:
        vehicle_part = vehicle_summary
    return _truncate(f"{vehicle_part}: {components_title_part(raw_components)}")


def _plural(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def reported_line(crash: bool, fire: bool, injuries: int, deaths: int) -> str | None:
    """``crash; fire; 2 injuries; 1 death`` (only what is reported), or ``None`` when nothing is."""
    parts: list[str] = []
    if crash:
        parts.append("crash")
    if fire:
        parts.append("fire")
    if injuries:
        parts.append(_plural(injuries, "injury", "injuries"))
    if deaths:
        parts.append(_plural(deaths, "death", "deaths"))
    return "; ".join(parts) if parts else None


def recall_body_text(
    title: str,
    vehicle_summary: str,
    raw_components: list[str],
    defect: str,
    consequence: str,
    remedy: str,
) -> str:
    """The text chunked for a recall (template in the module docs)."""
    lines = [title, f"Vehicles: {vehicle_summary}", f"Components: {'; '.join(raw_components)}"]
    lines.append(f"Defect: {defect}")
    if consequence:
        lines.append(f"Consequence: {consequence}")
    if remedy:
        lines.append(f"Remedy: {remedy}")
    return "\n".join(lines)


def complaint_body_text(
    title: str,
    vehicle_summary: str,
    raw_components: list[str],
    reported: str | None,
    narrative: str,
) -> str:
    """The text chunked for a complaint (template in the module docs)."""
    lines = [title, f"Vehicles: {vehicle_summary}", f"Components: {'; '.join(raw_components)}"]
    if reported:
        lines.append(f"Reported: {reported}")
    lines.append(f"{NARRATIVE_LABEL}{narrative}")
    return "\n".join(lines)


def _vehicle_key(vehicles: list[Vehicle]) -> str:
    return "\n".join(f"{v.make}|{v.model}|{v.model_year}" for v in vehicles)  # already sorted


# --------------------------------------------------------------------------------------------------
# Builder
# --------------------------------------------------------------------------------------------------


class RecordBuilder:
    """Turns parsed recalls and complaints into domain records, collecting :class:`BuildStats`.

    One builder per ingestion run: ``stats`` accumulates over every record built with it.
    """

    def __init__(
        self,
        normaliser: Normaliser,
        scope_filter: ScopeFilter,
        *,
        scrub: Scrubber | None = None,
    ) -> None:
        self.normaliser = normaliser
        self.scope_filter = scope_filter
        self._pii = PiiScrubber() if scrub is None else None
        self._scrub: Scrubber = scrub if scrub is not None else self._pii or PiiScrubber()
        self.stats = BuildStats()

    def scrub(self, text: str) -> str:
        """Scrub one free-text field (NFR-PRIV-03); the default scrubber's count goes into the stats."""
        scrubbed = self._scrub(text)
        if self._pii is not None:
            self.stats.pii_replacements = self._pii.replacements
        return scrubbed

    # -- shared steps ---------------------------------------------------------------------------

    def _in_scope_vehicles(self, parsed: tuple[ParsedVehicle, ...]) -> list[Vehicle]:
        """Normalised, de-duplicated vehicles that are in scope; counts the dropped ones."""
        kept = [v for v in parsed if self.scope_filter.is_in_scope(v.make, v.model_year)]
        self.stats.vehicles_dropped += len(parsed) - len(kept)
        return self.normaliser.vehicles(kept)

    def _reject(self, file_name: str, row_number: int, exc: Exception) -> None:
        self.stats.records_invalid += 1
        self.stats.rejected.append(RejectedRow(file_name, row_number, None, f"invalid record: {exc}"))

    # -- recalls --------------------------------------------------------------------------------

    def build_recall(self, parsed: ParsedRecall, provenance: Provenance) -> Recall | None:
        """The domain recall, or ``None`` when no vehicle of the campaign is in scope."""
        stats = self.stats
        stats.records_in += 1
        vehicles = self._in_scope_vehicles(parsed.vehicles)
        if not vehicles:
            stats.records_out_of_scope += 1
            return None
        components = self.normaliser.components(parsed.components)
        raws = [ref.component_raw for ref in components.refs]
        defect = self.scrub(parsed.defect_summary)
        consequence = self.scrub(parsed.consequence)
        remedy = self.scrub(parsed.remedy)
        summary = compute_vehicle_summary(vehicles)
        title = recall_title(parsed.campaign_number, raws)
        body = recall_body_text(title, summary, raws, defect, consequence, remedy)
        content_hash = make_content_hash(
            body,
            _RECALL_HASH_TAG,
            parsed.campaign_number,
            iso_date(parsed.report_date),
            parsed.manufacturer,
            parsed.potentially_affected,
            _vehicle_key(vehicles),
            "\n".join(raws),
        )
        try:
            record = Recall(
                id=recall_id(parsed.campaign_number),
                source_id=parsed.campaign_number,
                title=title,
                vehicle_summary=summary,
                vehicles=vehicles,
                components=list(components.refs),
                body_text=body,
                content_hash=content_hash,
                source_file=provenance.source_file,
                retrieved_at=provenance.retrieved_at,
                last_ingestion_run_id=provenance.run_id,
                report_date=parsed.report_date,
                defect_summary=defect,
                consequence=consequence,
                remedy=remedy,
                manufacturer=parsed.manufacturer,
                potentially_affected=parsed.potentially_affected,
            )
        except (ValidationError, ValueError) as exc:
            self._reject(provenance.source_file, parsed.first_row, exc)
            return None
        stats.records_built += 1
        stats.unmapped_components.update(components.unmapped)
        return record

    def recalls(self, parsed: Iterable[ParsedRecall], provenance: Provenance) -> Iterator[Recall]:
        """Build every recall of a stream, skipping the out-of-scope and invalid ones."""
        for item in parsed:
            record = self.build_recall(item, provenance)
            if record is not None:
                yield record

    # -- complaints -----------------------------------------------------------------------------

    def build_complaint(self, parsed: ParsedComplaint, provenance: Provenance) -> Complaint | None:
        """The domain complaint, or ``None`` when no vehicle of the complaint is in scope."""
        stats = self.stats
        stats.records_in += 1
        vehicles = self._in_scope_vehicles(parsed.vehicles)
        if not vehicles:
            stats.records_out_of_scope += 1
            return None
        components = self.normaliser.components(parsed.components)
        raws = [ref.component_raw for ref in components.refs]
        narrative = self.scrub(parsed.narrative)
        summary = compute_vehicle_summary(vehicles)
        title = complaint_title(vehicles, summary, raws)
        reported = reported_line(parsed.crash, parsed.fire, parsed.injuries, parsed.deaths)
        body = complaint_body_text(title, summary, raws, reported, narrative)
        content_hash = make_content_hash(
            body,
            _COMPLAINT_HASH_TAG,
            parsed.odi_number,
            iso_date(parsed.complaint_date),
            iso_date(parsed.incident_date),
            parsed.crash,
            parsed.fire,
            parsed.injuries,
            parsed.deaths,
            _vehicle_key(vehicles),
            "\n".join(raws),
        )
        try:
            record = Complaint(
                id=complaint_id(parsed.odi_number),
                source_id=parsed.odi_number,
                title=title,
                vehicle_summary=summary,
                vehicles=vehicles,
                components=list(components.refs),
                body_text=body,
                content_hash=content_hash,
                source_file=provenance.source_file,
                retrieved_at=provenance.retrieved_at,
                last_ingestion_run_id=provenance.run_id,
                incident_date=parsed.incident_date,
                complaint_date=parsed.complaint_date,
                narrative=narrative,
                crash=parsed.crash,
                fire=parsed.fire,
                injuries=parsed.injuries,
                deaths=parsed.deaths,
            )
        except (ValidationError, ValueError) as exc:
            self._reject(provenance.source_file, parsed.first_row, exc)
            return None
        stats.records_built += 1
        stats.unmapped_components.update(components.unmapped)
        return record

    def complaints(self, parsed: Iterable[ParsedComplaint], provenance: Provenance) -> Iterator[Complaint]:
        """Build every complaint of a stream, skipping the out-of-scope and invalid ones."""
        for item in parsed:
            record = self.build_complaint(item, provenance)
            if record is not None:
                yield record


__all__ = [
    "NARRATIVE_LABEL",
    "TITLE_MAX_LENGTH",
    "BuildStats",
    "Provenance",
    "RecordBuilder",
    "complaint_body_text",
    "complaint_title",
    "components_title_part",
    "recall_body_text",
    "recall_title",
    "reported_line",
]
