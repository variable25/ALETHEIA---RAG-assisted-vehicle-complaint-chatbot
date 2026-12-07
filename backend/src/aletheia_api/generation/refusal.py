"""Refusal response (FR-GEN-04, UC-05): fixed text, data coverage and up to 2 suggested rephrasings.

A refusal is a correct answer, not an error. It says the data does not cover the question, says what the
data does cover, and offers two in-scope questions to try. It contains **no citations and no facts**:
the suggestions are built from templates and the user's own filters or the vehicle of the nearest records,
never from record text, and no LLM writes any of it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from aletheia_api.generation.router import Language
from aletheia_api.repositories.record_repo import CoverageInfo, RecordInfo
from aletheia_api.retrieval.models import Filters, RetrievalError
from aletheia_api.retrieval.vehicle import display_name

logger = logging.getLogger(__name__)

# The default load scope (D-08, FR-ING-04), used when the database cannot tell.
DEFAULT_YEARS = (2019, 2025)
MAX_SUGGESTIONS = 2
COVERAGE_TTL_S = 600.0

_HEADING = {
    "en": "I can't answer that from the data. The recall and complaint data does not cover this question, "
    "so I won't guess.",
    "de": "Das kann ich aus den Daten nicht beantworten. Die Rückruf- und Beschwerdedaten decken diese Frage "
    "nicht ab, deshalb rate ich nicht.",
}

_GENERIC = {
    "en": [
        "Are there brake recalls for the 2021 Ford F-150?",
        "What do owners complain about with the Tesla Model 3 steering?",
    ],
    "de": [
        "Gibt es Bremsen-Rückrufe für den Ford F-150 Baujahr 2021?",
        "Worüber beschweren sich Halter beim Tesla Model 3 im Bereich Lenkung?",
    ],
}


def coverage_text(language: Language, coverage: CoverageInfo | None) -> str:
    """ "Data covers ..." sentence with the model-year range and the last load date."""
    first, last = DEFAULT_YEARS
    loaded = None
    if coverage is not None:
        first = coverage.year_min or first
        last = coverage.year_max or last
        loaded = coverage.last_loaded
    if language == "de":
        text = (
            f"Die Daten umfassen Pkw und leichte Lkw, Modelljahre {first} bis {last}, "
            "aus NHTSA-Rückrufen und -Beschwerden"
        )
        return f"{text} (Stand {loaded.strftime('%d.%m.%Y')})." if loaded else f"{text}."
    text = (
        f"The data covers cars and light trucks, model years {first} to {last}, "
        "from NHTSA recalls and complaints"
    )
    return f"{text} (last loaded {loaded.isoformat()})." if loaded else f"{text}."


def refusal_text(language: Language, coverage: CoverageInfo | None) -> str:
    return f"{_HEADING[language]} {coverage_text(language, coverage)}"


def _vehicle_label(language: Language, filters: Filters, nearest: list[RecordInfo]) -> str | None:
    """The vehicle to suggest: the user's own filter first, then the vehicle of the nearest record."""
    if filters.make:
        display = {m.upper(): m for info in nearest for m in info.makes}
        models = {m.upper(): m for info in nearest for m in info.models}
        make = display.get(filters.make, display_name(filters.make))
        if filters.model:
            return f"{make} {models.get(filters.model, display_name(filters.model))}"
        return f"{make} vehicles" if language == "en" else f"{make}-Fahrzeuge"
    for info in nearest:
        if info.makes and info.models:
            return f"{info.makes[0]} {info.models[0]}"
    return None


def suggestions(language: Language, filters: Filters, nearest: list[RecordInfo]) -> list[str]:
    """Up to 2 in-scope rephrasings (templates, no model)."""
    label = _vehicle_label(language, filters, nearest)
    if label is None:
        return _GENERIC[language][:MAX_SUGGESTIONS]
    if language == "de":
        out = [f"Gibt es Rückrufe für {label}?", f"Worüber beschweren sich Halter bei {label}?"]
    else:
        out = [f"Are there recalls for the {label}?", f"What do owners complain about with the {label}?"]
    return out[:MAX_SUGGESTIONS]


class CoverageCache:
    """Coverage changes only when data is loaded, so it is read at most every ``ttl`` seconds.

    A database error returns ``None`` (the refusal then uses the default scope text) and is not cached,
    so a refusal never fails because the coverage query did.
    """

    def __init__(
        self,
        load: Callable[[], CoverageInfo],
        ttl: float = COVERAGE_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._load = load
        self._ttl = ttl
        self._clock = clock
        self._lock = threading.Lock()
        self._value: CoverageInfo | None = None
        self._loaded_at = 0.0

    def get(self) -> CoverageInfo | None:
        with self._lock:
            if self._value is not None and self._clock() - self._loaded_at < self._ttl:
                return self._value
            try:
                self._value = self._load()
            except RetrievalError:
                logger.warning("coverage_unavailable")
                return self._value  # an older value is better than none
            self._loaded_at = self._clock()
            return self._value
