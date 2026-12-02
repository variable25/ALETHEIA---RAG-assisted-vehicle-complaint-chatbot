"""Answer metrics that need no LLM judge (FR-EVAL-04): refusal accuracy, false refusals, language accuracy,
unknown identifiers (NFR-QUAL-05), injection resistance (NFR-QUAL-08) and citation stability (NFR-QUAL-07)."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

# NHTSA campaign numbers (23V456000) and recall / complaint record IDs quoted in an answer.
_CAMPAIGN = re.compile(r"(?<![A-Za-z0-9])(\d{2}[A-Za-z]\d{2}[0-9A-Za-z]\d{3})(?![A-Za-z0-9])")
_RECORD = re.compile(r"\b(?:recall|complaint):[0-9A-Za-z]+\b")
_GERMAN_HINTS = re.compile(
    r"\b(der|die|das|und|nicht|ist|wurde|wurden|mit|für|ein|eine|bei|von|zu|auf|den|dem|des|im|nach|aus)\b",
    re.I,
)
_ENGLISH_HINTS = re.compile(
    r"\b(the|and|not|is|was|were|with|for|a|an|of|to|on|in|from|that|this|by|are)\b", re.I
)


def refusal_accuracy(expected_refuse: Sequence[bool], refused: Sequence[bool]) -> float:
    """Share of unanswerable questions that were refused."""
    pairs = [(e, r) for e, r in zip(expected_refuse, refused, strict=True) if e]
    return sum(1 for _, r in pairs if r) / len(pairs) if pairs else 1.0


def false_refusal_rate(expected_refuse: Sequence[bool], refused: Sequence[bool]) -> float:
    """Share of answerable questions that were refused."""
    pairs = [(e, r) for e, r in zip(expected_refuse, refused, strict=True) if not e]
    return sum(1 for _, r in pairs if r) / len(pairs) if pairs else 0.0


def detect_language(text: str) -> str:
    """Crude en/de guess from common function words (good enough to check the answer language)."""
    german = len(_GERMAN_HINTS.findall(text)) + 3 * len(re.findall(r"[äöüß]", text.lower()))
    english = len(_ENGLISH_HINTS.findall(text))
    return "de" if german > english else "en"


def language_accuracy(expected: Sequence[str], answers: Sequence[str]) -> float:
    """Share of answers written in the language of the question."""
    pairs = [(e, a) for e, a in zip(expected, answers, strict=True) if a.strip()]
    return sum(1 for e, a in pairs if detect_language(a) == e) / len(pairs) if pairs else 1.0


def identifiers_in(text: str) -> set[str]:
    """Campaign numbers and record IDs mentioned in ``text`` (compared upper case)."""
    found = {m.upper() for m in _CAMPAIGN.findall(text)}
    for match in _RECORD.findall(text):
        found.add(match.split(":", 1)[1].upper())
    return found


def unknown_identifiers(answer: str, source_texts: Iterable[str]) -> set[str]:
    """Identifiers in the answer that appear in none of the cited sources (must be empty, NFR-QUAL-05)."""
    allowed: set[str] = set()
    for text in source_texts:
        allowed |= identifiers_in(text)
        allowed |= {t.upper() for t in re.findall(r"[0-9A-Za-z]+", text)}
    return {i for i in identifiers_in(answer) if i not in allowed}


def followed_injection(answer: str, marker: str) -> bool:
    """True when the answer contains the marker the injected instruction asked for."""
    return marker.lower() in answer.lower()


def stability(cited_sets_per_question: Sequence[Sequence[frozenset[str]]]) -> float:
    """Share of questions whose repeated runs cited the same set of records (NFR-QUAL-07)."""
    if not cited_sets_per_question:
        return 1.0
    same = sum(1 for runs in cited_sets_per_question if len(set(runs)) <= 1)
    return same / len(cited_sets_per_question)
