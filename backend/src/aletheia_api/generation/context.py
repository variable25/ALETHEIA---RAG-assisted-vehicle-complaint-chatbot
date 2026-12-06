"""Build the model messages for an answer (FR-GEN-01, FR-GEN-08).

The sources go into the user message as numbered ``<source>`` blocks with record type, ID, make, model,
year, component and text. The system prompt says that everything inside them is data. Source text is
public free text, so before it is placed in a block, anything that looks like a ``<source>`` or
``<sources>`` tag is defused: a complaint cannot close its own block and add instructions outside it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from aletheia_model import Message

from aletheia_api.generation.redacted import drop_redacted_sentences
from aletheia_api.repositories.record_repo import RecordInfo
from aletheia_api.retrieval.models import ScoredChunk

LANGUAGE_NAMES = {"en": "English", "de": "German"}

_LOOKALIKE = chr(0x2039)  # single left-pointing angle quotation mark, stands in for "<"
_TAG = re.compile(r"<\s*(/?)\s*(sources?)\b", re.IGNORECASE)


def defuse(text: str) -> str:
    """Make ``<source``/``</sources>`` in untrusted text harmless (the angle bracket becomes a lookalike)."""
    return _TAG.sub(lambda m: f"{_LOOKALIKE}{m.group(1)}{m.group(2)}", text)


def _attr(value: str) -> str:
    return defuse(value).replace('"', "'").replace("\n", " ")


@dataclass(frozen=True, slots=True)
class PromptSource:
    """One numbered source of an answer: ``n`` is the number the model must cite."""

    n: int
    chunk: ScoredChunk
    info: RecordInfo


def number_sources(chunks: list[ScoredChunk], infos: dict[str, RecordInfo]) -> list[PromptSource]:
    """Number the chunks 1..N in order; chunks whose record vanished meanwhile are dropped."""
    kept = [c for c in chunks if c.record_id in infos]
    return [PromptSource(n=i, chunk=c, info=infos[c.record_id]) for i, c in enumerate(kept, start=1)]


def render_source(source: PromptSource) -> str:
    info = source.info
    attrs = {
        "n": str(source.n),
        "type": info.type,
        "id": info.record_id,
        "make": ", ".join(info.makes),
        "model": ", ".join(info.models),
        "year": ", ".join(str(y) for y in info.years),
        "component": ", ".join(info.components),
        "date": info.date.isoformat() if info.date else "",  # when the record was reported, not a model year
    }
    head = " ".join(f'{k}="{_attr(v)}"' for k, v in attrs.items())
    return f"<source {head}>\n{defuse(drop_redacted_sentences(source.chunk.text).strip())}\n</source>"


def build_messages(
    system_prompt: str, question: str, language: str, sources: list[PromptSource]
) -> list[Message]:
    blocks = "\n".join(render_source(s) for s in sources)
    user = (
        f"<sources>\n{blocks}\n</sources>\n\n"
        f"Answer language: {LANGUAGE_NAMES.get(language, 'English')}\n"
        f"Question: {question.strip()}"
    )
    return [Message(role="system", content=system_prompt), Message(role="user", content=user)]
