"""Real numbers for "how many" questions, counted in the database (FR-GEN-06).

"How many BMWs were recalled in 2022?" used to be answered from the six sources the search returned. Now
the service counts the matching records with one SQL query and states the count first, as a template
sentence (never written by the model, no citation). The cited examples follow as usual.

"In 2022" is read from the wording: a model year by default; with "recalled / announced / reported / filed
in 2022" it is the year the record was reported. The sentence always says which meaning was used.

Pure functions; the count and the vehicle catalog are injected, so it is tested without a database.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from aletheia_api.generation.memory import Topic, describe, topic_of
from aletheia_api.repositories.chunk_repo import CountFacts
from aletheia_api.retrieval.models import Filters
from aletheia_api.retrieval.vehicle import VehicleCatalog, display_name

Language = Literal["en", "de"]

_HOW_MANY = re.compile(r"\bhow\s+many\b|\bnumber\s+of\b|\bcount\b|\bwie\s*viele\b|\banzahl\b", re.IGNORECASE)
_DATE_VERB = re.compile(
    r"\b(?:recalled|announced|reported|filed|issued|launched|published|"
    r"zurückgerufen|zurueckgerufen|gemeldet|eingereicht|veröffentlicht|angekündigt)\b",
    re.IGNORECASE,
)
_RECALLED = re.compile(r"(?:recalled|zurückgerufen|zurueckgerufen)", re.IGNORECASE)
_MODEL_YEAR = re.compile(r"model\s*year|\bMY\b|modelljahr|baujahr", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class CountQuery:
    make: str | None
    model: str | None
    year_from: int | None  # model years
    year_to: int | None
    date_from: int | None  # report / filing years
    date_to: int | None
    kind: str | None  # "recall", "complaint" or None (both)
    years_from_question: bool = False  # the model years came from the words, not the filter


def asks_count(text: str) -> bool:
    return _HOW_MANY.search(text) is not None


def by_report_date(text: str) -> bool:
    """True when "in 2022" means the year a record was reported ("recalled in 2022")."""
    return _DATE_VERB.search(text) is not None and _MODEL_YEAR.search(text) is None


def count_query(
    asked: str, searched: str, filters: Filters, catalog: VehicleCatalog | None
) -> CountQuery | None:
    """What to count, or ``None`` when the message does not ask "how many".

    ``asked`` is the message as typed (it decides whether a count is wanted and what "in 2022" means);
    ``searched`` is the question as searched, with the conversation's vehicle and years added.
    """
    if not asks_count(asked):
        return None
    topic: Topic = topic_of(searched, catalog)
    make = filters.make or topic.make
    model = filters.model or (topic.model if topic.make == make else None)
    year_from, year_to = filters.year_from, filters.year_to
    date_from = date_to = None
    from_question = False
    if by_report_date(asked) and topic.year_from is not None:
        date_from, date_to = topic.year_from, topic.year_to
    elif year_from is None and year_to is None:
        year_from, year_to = topic.year_from, topic.year_to
        from_question = year_from is not None
    kind = topic.kind or ("recall" if _RECALLED.search(asked) else None)
    return CountQuery(make, model, year_from, year_to, date_from, date_to, kind, from_question)


def _number(n: int, language: Language) -> str:
    text = f"{n:,}"
    return text.replace(",", ".") if language == "de" else text


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


def count_text(query: CountQuery, facts: CountFacts, language: Language) -> str | None:
    """ "Counted in the data: 41 recalls for BMW, model year 2022, covering 123,456 potentially affected
    vehicles." ``None`` when nothing matches (the normal answer or refusal then speaks for itself)."""
    de = language == "de"
    recalls = facts.recalls if query.kind != "complaint" else 0
    complaints = facts.complaints if query.kind != "recall" else 0
    if recalls + complaints == 0:
        return None
    make = facts.make_display or (display_name(query.make) if query.make else "")
    model = facts.model_display or (display_name(query.model) if query.model else "")
    subject = describe(Topic(year_from=query.year_from, year_to=query.year_to), language)
    vehicle = " ".join(p for p in (make, model) if p)
    parts = [p for p in (vehicle, subject) if p]
    if query.date_from is not None:
        lo, hi = query.date_from, query.date_to or query.date_from
        span = str(lo) if lo == hi else f"{lo}-{hi}"
        parts.append(f"gemeldet {span}" if de else f"reported in {span}")
    scope = ", ".join(parts)
    names = {
        "en": (("recall", "recalls"), ("complaint", "complaints")),
        "de": (("Rückruf", "Rückrufe"), ("Beschwerde", "Beschwerden")),
    }[language]
    counted = [
        f"{_number(n, language)} {_plural(n, *words)}"
        for n, words in ((recalls, names[0]), (complaints, names[1]))
        if n
    ]
    joined = (" und " if de else " and ").join(counted)
    affected = _number(facts.affected, language)
    if de:
        text = f"Gezählt in den Daten: {joined}" + (f" für {scope}" if scope else "")
        if recalls and facts.affected:
            text += f"; diese Rückrufe nennen insgesamt {affected} potenziell betroffene Fahrzeuge"
            text += " (ganze Kampagnen)"
    else:
        text = f"Counted in the data: {joined}" + (f" for {scope}" if scope else "")
        if recalls and facts.affected:
            text += (
                f"; those recalls list {affected} potentially affected vehicles in total (whole campaigns)"
            )
    text += "."
    if query.date_from is not None:
        text += (
            " Gezählt nach Meldejahr, nicht nach Modelljahr."
            if de
            else " Counted by the year the record was reported, not the model year."
        )
    elif query.years_from_question:
        year = query.year_from
        text += (
            f" Die Jahreszahl gilt als Modelljahr; fragen Sie „zurückgerufen {year}“ für das Meldejahr."
            if de
            else f' The year is read as the model year; ask "recalled in {year}" to count by report year.'
        )
    return text
