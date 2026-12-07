"""Conversation memory for follow-up questions (FR-RET-05), without a model call.

The follow-up rewriter (an LLM call) turns "and for 2022?" into a standalone question. When it fails, or
its result is thrown away by the guard, the follow-up used to be searched as typed and lost its vehicle.
This module keeps what the conversation is about as a small **topic**: make, model, model years and
recalls or complaints. Each question changes only what it names and keeps the rest:

* "and for 2022?"      -> same make and model, year 2022
* "what about Toyota?" -> make Toyota, the old model is dropped, year and kind stay
* "only complaints"    -> same vehicle and years, complaints
* "I meant the Civic"  -> model Civic (of the make already in the conversation)

The topic is worked out again from the user's own questions on every turn, so nothing new is stored.
Only the user's words set it: a make or model that appeared only in an answer (the answer to "BMW complaints
2021" happened to name the 330i) never narrows the topic. The answers only help the rewriter with messages
that point back at them ("it", "that one", "the second one", "why?").

When the question as searched misses part of the topic, the missing part is added in brackets:
"and for 2022? (Honda Civic, model year 2022, recalls)". Search, the vehicle
boost, the selection note and the "understood as" line all read that text.

Pure functions, tested without a model or a database.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from aletheia_api.repositories.conversation_repo import Turn
from aletheia_api.retrieval.models import Filters
from aletheia_api.retrieval.vehicle import VehicleCatalog, asked_kind, display_name

Language = Literal["en", "de"]

_YEAR = re.compile(r"(?<![\dA-Za-z])(20(?:19|2[0-5]))(?![\dA-Za-z])")
_KIND_WORDS = {
    "en": {"recall": "recalls", "complaint": "complaints"},
    "de": {"recall": "Rückrufe", "complaint": "Beschwerden"},
}


@dataclass(frozen=True, slots=True)
class Topic:
    make: str | None = None
    model: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    kind: str | None = None  # "recall", "complaint" or None (both / not said)

    @property
    def empty(self) -> bool:
        return self == Topic()


def topic_of(text: str, catalog: VehicleCatalog | None, known_make: str | None = None) -> Topic:
    """What one question names. ``known_make`` lets "the Civic" find its make from the conversation."""
    make = model = None
    if catalog is not None:
        mention = catalog.find(text)
        if mention is not None:
            make, model = mention.make, mention.model
        else:
            make = catalog.find_make(text)
            if make is None:
                hit = (known_make and catalog.find_model(text, known_make)) or catalog.find_model(text)
                if hit:
                    make, model = hit
    years = sorted({int(y) for y in _YEAR.findall(text)})
    return Topic(
        make=make,
        model=model,
        year_from=years[0] if years else None,
        year_to=years[-1] if years else None,
        kind=asked_kind(text),
    )


def merge(previous: Topic, new: Topic) -> Topic:
    """The topic after a question: what it names replaces the old value, the rest is kept.

    A different make drops the old model (a Toyota has no Civic).
    """
    if new.make is not None and new.make != previous.make:
        make, model = new.make, new.model
    else:
        make, model = previous.make, new.model or previous.model
    if new.year_from is not None:
        year_from, year_to = new.year_from, new.year_to
    else:
        year_from, year_to = previous.year_from, previous.year_to
    return Topic(make, model, year_from, year_to, new.kind or previous.kind)


def conversation_topic(turns: Sequence[Turn], catalog: VehicleCatalog | None) -> Topic:
    """The topic after the earlier turns, oldest first, from the user's own questions only."""
    topic = Topic()
    for turn in turns:
        topic = merge(topic, topic_of(turn.question, catalog, topic.make))
    return topic


def with_filters(topic: Topic, filters: Filters | None) -> Topic:
    """The topic with the filters that apply to this question laid over it (they are what is searched)."""
    if filters is None:
        return topic
    if filters.make:
        same = topic.make == filters.make
        topic = replace(topic, make=filters.make, model=filters.model or (topic.model if same else None))
    if filters.year_from is not None or filters.year_to is not None:
        topic = replace(topic, year_from=filters.year_from, year_to=filters.year_to)
    return topic


# A follow-up that points back at the previous answer may take its details from that answer.
_POINTS_BACK = re.compile(
    r"\b(?:it|its|that|this|those|these|them|they|one|ones|first|second|third|last|latter|former|above|why|"
    r"es|dies\w*|jene\w*|erste\w*|zweite\w*|dritte\w*|letzte\w*|warum|wieso|weshalb)\b",
    re.IGNORECASE,
)


def points_back(message: str) -> bool:
    """True when the message refers to the previous answer ("the second one", "why?", "that recall")."""
    return _POINTS_BACK.search(message) is not None


def describe(topic: Topic, language: Language) -> str:
    """ "Honda Civic, model year 2022, recalls" (empty when the topic is empty)."""
    parts: list[str] = []
    vehicle = " ".join(display_name(p) for p in (topic.make, topic.model) if p)
    if vehicle:
        parts.append(vehicle)
    if topic.year_from is not None:
        word = "Modelljahr" if language == "de" else "model year"
        if topic.year_to is not None and topic.year_to != topic.year_from:
            word = "Modelljahre" if language == "de" else "model years"
            parts.append(f"{word} {topic.year_from}-{topic.year_to}")
        else:
            parts.append(f"{word} {topic.year_from}")
    if topic.kind is not None:
        parts.append(_KIND_WORDS[language][topic.kind])
    return ", ".join(parts)


_CITATION = re.compile(r"\[\d+\]")
_RECALL_WORD = re.compile(r"recall|r(?:ü|ue|u)ckruf", re.IGNORECASE)
_COMPLAINT_WORD = re.compile(r"complain|beschwerde", re.IGNORECASE)
MAX_REWRITE_WORDS = 40


def usable(
    rewrite: str,
    asked: str,
    turns: Sequence[Turn],
    catalog: VehicleCatalog | None,
    filters: Filters | None = None,
) -> bool:
    """False when a rewrite contradicts what the conversation and the message say.

    The model sometimes keeps the old year next to the new one ("ID.4 2021 ... im 2023"), keeps recalls
    when the user asked for complaints only, copies a whole answer sentence, or narrows "BMW" to the
    models an answer happened to list ("BMW 330i and M340i"). Such a rewrite is dropped and the message
    as typed is completed from the memory instead. Details from an answer are fine only when the message
    points back at it ("the second one").
    """
    if _CITATION.search(rewrite) or len(rewrite.split()) > MAX_REWRITE_WORDS:
        return False
    before = conversation_topic(turns, catalog)
    wanted = with_filters(merge(before, topic_of(asked, catalog, before.make)), filters)
    got = topic_of(rewrite, catalog, wanted.make)
    from_answer_ok = points_back(asked)
    if got.make is not None and got.make != wanted.make and not (wanted.make is None and from_answer_ok):
        return False
    if got.model is not None and got.model != wanted.model and not from_answer_ok:
        return False
    if got.year_from is not None and wanted.year_from is not None:
        if (got.year_from, got.year_to) != (wanted.year_from, wanted.year_to):
            return False
    opposite = {"recall": _COMPLAINT_WORD, "complaint": _RECALL_WORD}.get(wanted.kind or "")
    return not (opposite is not None and opposite.search(rewrite))


def missing(searched: Topic, wanted: Topic) -> Topic:
    """The parts of ``wanted`` that the searched question does not name."""
    same_vehicle = searched.make is None or searched.make == wanted.make
    return Topic(
        make=wanted.make if searched.make is None else None,
        model=wanted.model if same_vehicle and searched.model is None else None,
        year_from=wanted.year_from if searched.year_from is None else None,
        year_to=wanted.year_to if searched.year_from is None else None,
        kind=wanted.kind if searched.kind is None else None,
    )


def complete(
    question: str,
    asked: str,
    turns: Sequence[Turn],
    catalog: VehicleCatalog | None,
    language: Language,
    filters: Filters | None = None,
) -> str:
    """``question`` (the rewrite, or the message as typed) with the parts of the topic it misses in brackets.

    ``asked`` is the message as typed: only it changes the topic, a rewrite may only lose parts of it.
    ``filters`` (as searched for this question) win over the memory.
    """
    before = conversation_topic(turns, catalog)
    if before.empty:
        return question
    wanted = with_filters(merge(before, topic_of(asked, catalog, before.make)), filters)
    gap = missing(topic_of(question, catalog, wanted.make), wanted)
    if filters is not None:
        # what the filters set is searched anyway: only the memory's own parts go in brackets
        if filters.make:
            gap = replace(gap, make=None, model=None if filters.model or gap.model is None else gap.model)
        if filters.year_from is not None or filters.year_to is not None:
            gap = replace(gap, year_from=None, year_to=None)
    if gap.make is None and gap.model is not None and not (filters and filters.make):
        # the question names the make already: only the model is added, with its make for clarity
        gap = replace(gap, make=wanted.make)
    text = describe(gap, language)
    return f"{question} ({text})" if text else question
