"""LLM judge for citation precision and faithfulness, and its calibration (FR-EVAL-04, FR-EVAL-05).

The judge is a function ``complete(prompt) -> str`` (the EU Mistral model in a real run; a fake in tests), so
this module needs no provider library. It asks for one JSON object and treats anything else as "unsure",
which counts against the answer, never for it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

Complete = Callable[[str], str]

CITATION_PROMPT = """You check one sentence of an answer against the source it cites.
Source passage:
\"\"\"{source}\"\"\"
Sentence:
\"\"\"{sentence}\"\"\"
Does the source passage support the sentence? Reply with one JSON object: {{"supported": true or false}}"""

FAITHFULNESS_PROMPT = """You check an answer against the sources it was written from.
Sources:
{sources}
Answer:
\"\"\"{answer}\"\"\"
List how many claims the answer makes and how many of them the sources support.
Reply with one JSON object: {{"claims": <int>, "supported": <int>}}"""

_JSON = re.compile(r"\{.*?\}", re.DOTALL)
_SENTENCE = re.compile(
    r"(?<=[.!?])\s+(?!\[\d)|(?<=\])\s+(?=[A-ZÄÖÜ])"
)  # a marker after the full stop stays with its sentence
_MARKER = re.compile(r"\[(\d{1,2})\]")


def _parse(reply: str) -> dict[str, object] | None:
    match = _JSON.search(reply)
    if match is None:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def judge_citation(complete: Complete, sentence: str, source: str) -> bool | None:
    """True or False when the judge answered clearly, None when it did not."""
    data = _parse(complete(CITATION_PROMPT.format(source=source, sentence=sentence)))
    value = data.get("supported") if data else None
    return value if isinstance(value, bool) else None


def cited_sentences(answer: str) -> list[tuple[str, list[int]]]:
    """Sentences of the answer that carry citation markers, with the marker numbers."""
    out: list[tuple[str, list[int]]] = []
    for sentence in _SENTENCE.split(answer.strip()):
        numbers = [int(n) for n in _MARKER.findall(sentence)]
        if numbers:
            clean = re.sub(r"\s+([.!?,;])", r"\1", _MARKER.sub("", sentence)).strip()
            out.append((clean, numbers))
    return out


def citation_precision(complete: Complete, answer: str, sources: dict[int, str]) -> float | None:
    """Share of (sentence, citation) pairs whose source supports the sentence. None when nothing is cited.

    An unclear judge reply and a citation to a source that does not exist count as unsupported."""
    pairs = [(s, n) for s, numbers in cited_sentences(answer) for n in numbers]
    if not pairs:
        return None
    supported = 0
    for sentence, n in pairs:
        source = sources.get(n)
        if source is not None and judge_citation(complete, sentence, source) is True:
            supported += 1
    return supported / len(pairs)


def faithfulness(complete: Complete, answer: str, sources: Sequence[str]) -> float | None:
    """Share of the answer's claims that the sources support (None when the judge gave no usable count)."""
    block = "\n".join(f"[{i}] {text}" for i, text in enumerate(sources, start=1))
    data = _parse(complete(FAITHFULNESS_PROMPT.format(sources=block, answer=answer)))
    if not data:
        return None
    claims, supported = data.get("claims"), data.get("supported")
    if (
        not isinstance(claims, int)
        or not isinstance(supported, int)
        or claims <= 0
        or not 0 <= supported <= claims
    ):
        return None
    return supported / claims


# ----------------------------------------------------------------------------------------------- calibration


@dataclass(frozen=True, slots=True)
class Calibration:
    items: int
    agreed: int
    agreement: float
    accepted: bool
    disagreements: list[str]


def calibrate(
    labels: dict[str, bool], verdicts: dict[str, bool | None], threshold: float = 0.8
) -> Calibration:
    """Compare the judge with the developer's hand labels (FR-EVAL-05: accept at 80 % agreement or more).

    An unclear verdict (None) counts as a disagreement."""
    ids = sorted(labels)
    if not ids:
        raise ValueError("no hand labels")
    agreed = [i for i in ids if verdicts.get(i) is labels[i]]
    disagreements = [i for i in ids if i not in agreed]
    agreement = len(agreed) / len(ids)
    return Calibration(len(ids), len(agreed), agreement, agreement >= threshold, disagreements)
