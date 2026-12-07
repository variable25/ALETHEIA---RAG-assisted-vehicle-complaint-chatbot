"""What a question searches when its words and the filter chips disagree, and why a refusal happened.

The question wins, for that question only: with the chip "BMW X3, 2021-2022" set, "any recalls in 2023?"
searches model year 2023 of the BMW X3. The chip stays, and the answer says what was searched instead:
"Searched model year 2023 instead of your filter (model years 2021-2022), for this question only."

A refusal says why when the reason is known: a model year outside the data, or a filter that limited
the search. Template sentences, no model call. Pure functions, tested without a database.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Literal

from aletheia_api.generation.memory import Topic, describe
from aletheia_api.repositories.record_repo import CoverageInfo
from aletheia_api.retrieval.models import Filters

Language = Literal["en", "de"]

DEFAULT_YEARS = (2019, 2025)
_ANY_YEAR = re.compile(r"(?<![\dA-Za-z])((?:19[5-9]|20\d)\d)(?![\dA-Za-z])")


@dataclass(frozen=True, slots=True)
class Override:
    """The filters as searched and, when the question changed them, what it changed."""

    filters: Filters
    searched: Topic | None = None  # the parts the question set ("model year 2023")
    instead_of: Topic | None = None  # the filter values they replaced


def question_filters(filters: Filters, asked: Topic) -> Override:
    """The filters for this question: where the question names a different vehicle or year, it wins."""
    make, model = filters.make, filters.model
    year_from, year_to = filters.year_from, filters.year_to
    searched = replaced = Topic()
    if asked.make is not None and filters.make is not None and asked.make != filters.make:
        make, model = asked.make, asked.model
        searched = replace(searched, make=make, model=model)
        replaced = replace(replaced, make=filters.make, model=filters.model)
    elif (
        asked.model is not None
        and filters.model is not None
        and asked.model != filters.model
        and asked.make in (None, filters.make)
    ):
        make, model = filters.make or asked.make, asked.model
        searched = replace(searched, make=make, model=model)
        replaced = replace(replaced, make=filters.make, model=filters.model)
    has_filter_years = filters.year_from is not None or filters.year_to is not None
    if asked.year_from is not None and has_filter_years:
        if (asked.year_from, asked.year_to) != (filters.year_from, filters.year_to):
            year_from, year_to = asked.year_from, asked.year_to
            searched = replace(searched, year_from=year_from, year_to=year_to)
            replaced = replace(replaced, year_from=filters.year_from, year_to=filters.year_to)
    if searched.empty:
        return Override(filters)
    effective = filters.model_copy(
        update={"make": make, "model": model, "year_from": year_from, "year_to": year_to}
    )
    return Override(effective, searched, replaced)


def override_note(override: Override, language: Language) -> str | None:
    """ "Searched model year 2023 instead of your filter (model years 2021-2022), for this question only." """
    if override.searched is None or override.instead_of is None:
        return None
    new = describe(override.searched, language)
    old = describe(override.instead_of, language) or ("alle" if language == "de" else "all")
    if language == "de":
        return f"Für diese Frage wurde {new} statt Ihres Filters ({old}) durchsucht, nur dieses Mal."
    return f"Searched {new} instead of your filter ({old}), for this question only."


def filters_topic(filters: Filters) -> Topic:
    return Topic(filters.make, filters.model, filters.year_from, filters.year_to)


def _filter_text(filters: Filters, language: Language) -> str:
    parts = [describe(filters_topic(filters), language)]
    if filters.components:
        parts.append(", ".join(c.title() for c in filters.components))
    return ", ".join(p for p in parts if p)


def _years(coverage: CoverageInfo | None) -> tuple[int, int]:
    first, last = DEFAULT_YEARS
    if coverage is not None:
        first = coverage.year_min or first
        last = coverage.year_max or last
    return first, last


def refusal_reasons(
    question: str, filters: Filters, overridden: bool, coverage: CoverageInfo | None, language: Language
) -> list[str]:
    """Sentences that say why nothing was found, when the reason is known."""
    reasons: list[str] = []
    first, last = _years(coverage)
    outside = sorted({int(y) for y in _ANY_YEAR.findall(question) if not first <= int(y) <= last})
    if outside:
        years = ", ".join(str(y) for y in outside)
        if language == "de":
            reasons.append(f"{years} liegt außerhalb der Daten (Modelljahre {first} bis {last}).")
        else:
            reasons.append(f"{years} is outside the data, which covers model years {first} to {last}.")
    active = filters.make or filters.model or filters.components
    active = active or filters.year_from is not None or filters.year_to is not None
    if active and not overridden:
        text = _filter_text(filters, language)
        if language == "de":
            reasons.append(
                f"Durchsucht wurden nur Datensätze in Ihrem Filter ({text}). "
                "Ohne Filter wird alles durchsucht."
            )
        else:
            reasons.append(
                f"Only records within your filter ({text}) were searched. "
                "Clear the filter to search everything."
            )
    return reasons
