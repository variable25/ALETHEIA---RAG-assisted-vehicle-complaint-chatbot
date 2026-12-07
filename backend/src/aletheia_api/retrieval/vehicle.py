"""Vehicle named in a question (FR-RET-02: the make, model and year of a question must count).

A recall chunk lists only the first few vehicles of its record ("BMW 230I, 840I, Alpina B8 +5 more"),
so neither the vector nor the full-text search can tell that a recall also covers the Z4. The full
vehicle list lives in ``record_vehicles``. This module finds the make and model that a question
names, by matching the question against the (make, model) pairs of the database, so the retriever can
run an extra search limited to that vehicle. It is a boost, not a filter: the normal searches still
run over everything the user's own filters allow.

Pure functions and one small class, so it is tested without a database.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_YEAR = re.compile(r"(?<![\dA-Za-z])(20(?:19|2[0-5]))(?![\dA-Za-z])")
# "recall", "recalled", "recalls", "Rückruf", "Rückrufe", "Rückrufaktion", also without umlauts.
_RECALL_INTENT = re.compile(r"recall|r(?:ü|ue|u)ckruf", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class VehicleMention:
    make: str
    model: str
    year: int | None


def _normalise(text: str) -> str:
    """Upper-case, every run of characters other than letters, digits and dots becomes one space."""
    return re.sub(r"[^A-Z0-9.]+", " ", text.upper()).strip()


# Short names people use for a make ("VW ID.4", "Chevy Bolt", "Mercedes GLE"), written out the way the
# database spells the make. Applied to normalised text, so every name is upper case and space separated.
_MAKE_ALIASES = (
    (re.compile(r"(?<= )VW(?= )"), "VOLKSWAGEN"),
    (re.compile(r"(?<= )CHEVY(?= )"), "CHEVROLET"),
    (re.compile(r"(?<= )MERCEDES(?= )(?! BENZ | MAYBACH )"), "MERCEDES BENZ"),
    (re.compile(r"(?<= )(?<!LAND )RANGE ROVER(?= )"), "LAND ROVER RANGE ROVER"),
)


def _padded(texts: tuple[str, ...]) -> str:
    """The texts normalised, short make names written out, with a space at both ends for whole-word search.

    Plurals are matched too: "bmws", "Teslas" and "Civics" also add "BMW", "TESLA" and "CIVIC" at the end.
    A possessive needs nothing extra: "BMW's" is normalised to "BMW S", which already holds "BMW".
    """
    padded = " " + " ".join(_normalise(t) for t in texts) + " "
    for pattern, name in _MAKE_ALIASES:
        padded = pattern.sub(name, padded)
    singulars = [w[:-1] for w in padded.split() if len(w) >= 4 and w.endswith("S")]
    return padded + " ".join(singulars) + " " if singulars else padded


def display_name(name: str) -> str:
    """How a make or model is written for people: "HONDA" -> "Honda", "MERCEDES-BENZ" -> "Mercedes-Benz".

    Short or mixed names stay as they are: "BMW", "KIA", "CR-V", "F-150", "ID.4", "M340I".
    """

    def part(p: str) -> str:
        return p.title() if p.isalpha() and len(p) > 3 else p

    return " ".join("-".join(part(p) for p in w.split("-")) for w in name.split())


_COMPLAINT_INTENT = re.compile(r"complain|beschwerde", re.IGNORECASE)


def asked_kind(*texts: str) -> str | None:
    """ "recall" or "complaint" when the question asks for only one of them, else ``None`` (both)."""
    recall = mentions_recall(*texts)
    complaint = any(_COMPLAINT_INTENT.search(t) for t in texts)
    if recall and not complaint:
        return "recall"
    if complaint and not recall:
        return "complaint"
    return None


def find_year(*texts: str) -> int | None:
    """The first 2019-2025 number in the texts (a model year the question asks about)."""
    match = next((m for t in texts if (m := _YEAR.search(t))), None)
    return int(match.group(1)) if match else None


def mentions_recall(*texts: str) -> bool:
    """True when the question asks about recalls (so the extra search can be limited to recalls)."""
    return any(_RECALL_INTENT.search(t) for t in texts)


class VehicleCatalog:
    """The (make, model) pairs of the database, matched against question text."""

    def __init__(self, pairs: Iterable[tuple[str, str]]) -> None:
        by_make: dict[str, list[tuple[str, str]]] = {}
        make_original: dict[str, str] = {}
        for make, model in pairs:
            norm_make, norm_model = _normalise(make), _normalise(model)
            if not norm_make or not norm_model:
                continue
            make_original.setdefault(norm_make, make)
            by_make.setdefault(norm_make, []).append((norm_model, model))
        self._makes = make_original
        # Longest model name first, so "SANTA FE HYBRID" wins over "SANTA FE".
        self._models = {
            make: sorted(set(models), key=lambda m: (-len(m[0]), m[0])) for make, models in by_make.items()
        }

    def __len__(self) -> int:
        return len(self._makes)

    def find_make(self, *texts: str) -> str | None:
        """The make named in the texts as whole words (the longest when several), or ``None``.

        For questions like "all Mercedes-Benz recalls in 2021" that name no model.
        """
        padded = _padded(texts)
        found = [n for n in self._makes if f" {n} " in padded]
        return self._makes[max(found, key=len)] if found else None

    def find_makes(self, *texts: str) -> set[str]:
        """Every make named in the texts as whole words (an empty set when none)."""
        padded = _padded(texts)
        return {make for n, make in self._makes.items() if f" {n} " in padded}

    def find_model(self, text: str, make: str | None = None) -> tuple[str, str] | None:
        """(make, model) for a model named without its make ("I meant the Civic"), or ``None``.

        With ``make`` only that make's models count. Without it the model must belong to one make only.
        Short model names without a digit ("ONE", "UP") are ignored: they are ordinary words too.
        """
        padded = _padded((text,))
        hits: dict[str, tuple[int, str]] = {}
        for norm_make, models in self._models.items():
            if make is not None and self._makes[norm_make] != make:
                continue
            for norm_model, model in models:
                distinctive = len(norm_model) >= 4 or any(c.isdigit() for c in norm_model)
                if distinctive and f" {norm_model} " in padded:
                    hits[self._makes[norm_make]] = (len(norm_model), model)
                    break
        if len(hits) != 1:
            return None
        found_make, (_, model) = next(iter(hits.items()))
        return found_make, model

    def find(self, *texts: str) -> VehicleMention | None:
        """The vehicle named in the texts, or ``None``.

        The make must appear as whole words, then the longest model of that make that appears as
        whole words. The year is the first 2019-2025 number in the texts. When several makes match
        (a question that compares two), the make with the longest matching model wins.
        """
        padded = _padded(texts)
        best: tuple[int, str, str] | None = None
        for norm_make, make in self._makes.items():
            if f" {norm_make} " not in padded:
                continue
            for norm_model, model in self._models[norm_make]:
                if f" {norm_model} " in padded:
                    if best is None or len(norm_model) > best[0]:
                        best = (len(norm_model), make, model)
                    break
        if best is None:
            return None
        year_match = next((m for t in texts if (m := _YEAR.search(t))), None)
        return VehicleMention(best[1], best[2], int(year_match.group(1)) if year_match else None)
