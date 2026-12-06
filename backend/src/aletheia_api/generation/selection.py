"""Note under an answer that shows only a selection of the matching records (FR-GEN-06).

"Give me the recall data of all Mercedes-Benz cars in 2021" has 93 matching recalls, but an answer cites
two or three of them. Without a hint the user thinks that is all. When the question names a make and/or a
model year, the service counts the matching records with one cheap SQL count and, if there are more than the
answer cites, appends one template sentence (never written by the model, no citation) in the answer language.
The note goes into the answer text, so no API field changes.

Pure functions and a small class; the count and the vehicle catalog are injected, so it is tested
without a database.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from aletheia_api.retrieval.models import Filters
from aletheia_api.retrieval.vehicle import VehicleCatalog, asked_kind, find_year

logger = logging.getLogger(__name__)

Language = Literal["en", "de"]
Count = Callable[
    [str | None, str | None, int | None, int | None, str | None], tuple[int, str | None, str | None]
]

RANGE_DASH = chr(0x2013)  # en dash in "2020-2022"
_TYPE = {
    "en": {"recall": "recalls", "complaint": "complaints", None: "records"},
    "de": {"recall": "Rückrufe", "complaint": "Beschwerden", None: "Datensätze"},
}


@dataclass(frozen=True, slots=True)
class Selection:
    make: str | None
    model: str | None
    year_from: int | None
    year_to: int | None
    kind: str | None  # "recall", "complaint" or None (both)


def _years(selection: Selection, language: Language) -> str:
    lo, hi = selection.year_from, selection.year_to
    de = language == "de"
    if lo is None and hi is None:
        return ""
    if lo == hi:
        return f"{'Modelljahr' if de else 'model year'} {lo}"
    if lo is not None and hi is not None:
        return f"{'Modelljahre' if de else 'model years'} {lo}{RANGE_DASH}{hi}"
    if lo is not None:
        return f"Modelljahr {lo} oder später" if de else f"model year {lo} or later"
    return f"Modelljahr {hi} oder früher" if de else f"model year {hi} or earlier"


def selection_text(
    language: Language, shown: int, total: int, selection: Selection, make_name: str, model_name: str = ""
) -> str:
    """The template sentence, in ``language``."""
    vehicle = " ".join(p for p in (make_name, model_name or (selection.model or "").title()) if p)
    subject = " ".join(p for p in (vehicle, _years(selection, language)) if p)
    kind = _TYPE[language][selection.kind]
    if language == "de":
        return (
            f"Diese Antwort nennt {shown} der {total} erfassten {kind} für {subject}. "
            "Mit Modell oder Komponente lässt sich die Auswahl eingrenzen."
        )
    return (
        f"This answer cites {shown} of the {total} {kind} in the data for {subject}. "
        "Add a model or component to narrow it down."
    )


def resolve_selection(
    question_texts: tuple[str, ...], filters: Filters, catalog: VehicleCatalog
) -> Selection | None:
    """The vehicle selection a question asks for: the user's filters first, the question's words second.

    ``None`` when neither a make nor a model year is known (nothing to count), or when a component filter
    narrows the records in a way the sentence could not describe.
    """
    if filters.components:
        return None
    mention = catalog.find(*question_texts)
    make = filters.make or (mention.make if mention else None) or catalog.find_make(*question_texts)
    model = filters.model or (mention.model if mention and mention.make == make else None)
    year_from, year_to = filters.year_from, filters.year_to
    if year_from is None and year_to is None:
        year = find_year(*question_texts)
        year_from = year_to = year
    if make is None and year_from is None and year_to is None:
        return None
    return Selection(make, model, year_from, year_to, asked_kind(*question_texts))


class SelectionNote:
    """Builds the sentence for an answer (or ``None`` when it is not needed)."""

    def __init__(self, catalog: Callable[[], VehicleCatalog], count: Count) -> None:
        self._catalog = catalog
        self._count = count

    async def note(
        self,
        question_texts: tuple[str, ...],
        filters: Filters,
        language: Language,
        cited_record_ids: list[str],
    ) -> str | None:
        try:
            catalog = await asyncio.to_thread(self._catalog)
            selection = resolve_selection(question_texts, filters, catalog)
            if selection is None:
                return None
            total, make_display, model_display = await asyncio.to_thread(
                self._count,
                selection.make,
                selection.model,
                selection.year_from,
                selection.year_to,
                selection.kind,
            )
        except Exception:  # the note is an extra, never a reason to lose the answer
            logger.warning("selection_note_failed")
            return None
        prefix = f"{selection.kind}:" if selection.kind else ""
        shown = len({r for r in cited_record_ids if r.startswith(prefix)})
        if shown == 0 or total <= shown:  # nothing of the asked kind cited, or the answer shows all of them
            return None
        make_name = make_display or (selection.make or "").title()
        return selection_text(language, shown, total, selection, make_name, model_display or "")
