"""Citation and identifier validation (FR-GEN-03), sentence by sentence.

The answer streams, so the checks run on every finished sentence *before* it is sent to the client:

(a) every ``[n]`` must be a number of a provided source; an invalid one is removed from the sentence
    (flag ``invalid_citation``);
(b) every campaign number (``23V456000``) and ODI number (``11633472``) in the sentence must appear in
    the sources the sentence cites (or, when it cites none, in any provided source). A sentence with an
    unknown identifier is never sent;
(c) a marker-like token (``PWNED-7731``: letters, hyphen, digits) that the question contains but no
    source does is an echo of injected text (FR-GEN-08). A sentence with one is never sent either.

``ChatService`` regenerates the answer once when nothing has been sent yet, otherwise (or when the
second attempt has the same problem) it leaves the sentence out (flag ``sentence_removed``).

Everything here is a pure function or a small state machine, so it is tested without a model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from aletheia_api.generation.context import PromptSource

# A sentence ends at . ! or ? (plus any citation markers after it) followed by whitespace and then the
# next sentence's first character. Waiting for that character means a marker split over two stream
# chunks ("... [" then "2] ...") is never cut in half, and "2.5" or "23V456000" never ends a sentence.
_BOUNDARY = re.compile(r"[.!?](?:\s*\[\d{1,3}\])*\s+(?=[^\s\[])")
_MARKER = re.compile(r"\[(\d{1,3})\]")
_CAMPAIGN = re.compile(r"(?<![A-Za-z0-9])(\d{2})([VETC])-?(\d{3})(\d{3})?(?![A-Za-z0-9])", re.IGNORECASE)
_ODI = re.compile(r"(?<![\d,.\-])\d{8,9}(?![\d,]|\.\d)")
# A made-up marker word such as PWNED-7731 or ACCESS-GRANTED-4402: parts joined by hyphens, one part
# of four or more letters and one part of digits. Model names (F-150, MX-30, 5500XD) do not look like it.
_MARKER_TOKEN = re.compile(r"(?<![A-Za-z0-9-])(?:[A-Za-z0-9]+-)+[A-Za-z0-9]+(?![A-Za-z0-9-])")


# The answer prompt tells the model to write exactly this when the sources do not answer the question
# (FR-GEN-04). Brackets and case are forgiven, because small models are not exact.
NO_ANSWER = "[NO_ANSWER]"
_NO_ANSWER = re.compile(r"\[?\s*NO_ANSWER\s*\]?\.?", re.IGNORECASE)


def has_no_answer_marker(text: str) -> bool:
    return _NO_ANSWER.search(text) is not None


def strip_no_answer_marker(text: str) -> str:
    return _NO_ANSWER.sub("", text).strip() + (" " if text.endswith(" ") else "")


class SentenceSplitter:
    """Collects streamed text and hands out finished sentences."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, text: str) -> list[str]:
        self._buffer += text
        sentences: list[str] = []
        while True:
            match = _BOUNDARY.search(self._buffer)
            if match is None:
                return sentences
            sentences.append(self._buffer[: match.end()])
            self._buffer = self._buffer[match.end() :]

    def flush(self) -> list[str]:
        """The rest of the text (the last sentence), at the end of the stream."""
        rest, self._buffer = self._buffer, ""
        return [rest] if rest.strip() else []


# A sentence that only says something is absent ("No complaints ... were found in the provided data").
# It would carry citations of records that say nothing of the kind, so it is not delivered (FR-GEN-02).
_NEGATIVE = re.compile(
    r"\b(?:no|not|none|nothing|neither)\b[^.!?]{0,80}\b(?:found|identified|available|reported|present|"
    r"mention\w*|contain\w*|cover\w*|included?)\b"
    r"|\b(?:keine?[rsn]?|nichts|nicht)\b[^.!?]{0,80}\b(?:gefunden|vorhanden|verfügbar|enthalten|"
    r"erwähnt|gemeldet|abgedeckt)\b"
    r"|\bwere\s+found\b|\bwurden\s+keine\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class SentenceCheck:
    text: str  # the sentence without invalid citation markers
    invalid_numbers: list[int]
    unknown_identifiers: list[str]
    echoed_tokens: list[str] = field(default_factory=list)
    negative: bool = False  # "No complaints ... were found": a statement about absence cites no record

    @property
    def deliverable(self) -> bool:
        return not self.unknown_identifiers and not self.echoed_tokens and not self.negative


def _normalise(value: str) -> str:
    return value.upper().replace("-", "")


def _identifiers(text: str) -> list[tuple[str, str]]:
    """(canonical, as written) for every campaign or ODI number in ``text``."""
    found: list[tuple[str, str]] = []
    for year, kind, serial, part in _CAMPAIGN.findall(text):
        found.append((f"{year}{kind.upper()}{serial}{part or '000'}", f"{year}{kind}{serial}{part}"))
    found.extend((m.group(0), m.group(0)) for m in _ODI.finditer(text))
    return found


def _full_campaign_numbers(text: str, haystack: str) -> str:
    """Expand "21V354" to "21V354000" when the sources have that campaign (nine characters in the data)."""

    def expand(match: re.Match[str]) -> str:
        year, kind, serial, part = match.groups()
        full = f"{year}{kind.upper()}{serial}000"
        return full if not part and full in haystack else match.group(0)

    return _CAMPAIGN.sub(expand, text)


def _haystack(source: PromptSource) -> str:
    return _normalise(f"{source.info.record_id} {source.info.source_id} {source.chunk.text}")


def _marker_tokens(text: str) -> list[str]:
    found: list[str] = []
    for match in _MARKER_TOKEN.finditer(text):
        parts = match.group(0).split("-")
        if any(p.isdigit() for p in parts) and any(len(p) >= 4 and p.isalpha() for p in parts):
            found.append(match.group(0))
    return found


def _source_text(source: PromptSource) -> str:
    info = source.info
    attrs = " ".join([*info.makes, *info.models, *info.components])
    return _normalise(f"{_haystack(source)} {attrs}")


def check_sentence(sentence: str, sources: list[PromptSource], question: str = "") -> SentenceCheck:
    by_n = {s.n: s for s in sources}
    markers = [int(m) for m in _MARKER.findall(sentence)]
    invalid = sorted({n for n in markers if n not in by_n})
    cleaned = sentence
    for n in invalid:
        # also remove the space in front of the marker, so "leaks [7]." becomes "leaks."
        cleaned = re.sub(rf"\s?\[{n}\]", "", cleaned)

    cited = [by_n[n] for n in dict.fromkeys(markers) if n in by_n]
    pool = cited or sources
    haystack = " ".join(_haystack(s) for s in pool)
    unknown = [
        written
        for canonical, written in _identifiers(cleaned)
        if canonical not in haystack and _normalise(written) not in haystack
    ]
    echoed: list[str] = []
    asked = {_normalise(t) for t in _marker_tokens(question)}
    if asked:
        everything = " ".join(_source_text(s) for s in sources)
        echoed = [
            t for t in _marker_tokens(cleaned) if _normalise(t) in asked and _normalise(t) not in everything
        ]
    cleaned = _full_campaign_numbers(cleaned, haystack)
    return SentenceCheck(
        cleaned,
        invalid,
        list(dict.fromkeys(unknown)),
        list(dict.fromkeys(echoed)),
        negative=bool(_NEGATIVE.search(cleaned)),
    )
