"""Sentences with a removed phone number or e-mail address are left out of what people and the model read.

Ingestion replaced phone numbers and e-mail addresses by ``[removed]`` (NFR-PRIV-03). In a recall that
leaves sentences like "Owners may contact Ford customer service at [removed]." which help nobody, so the
whole sentence is dropped from the model's sources and from the excerpts on the source cards. The stored
text is not changed, so passage offsets stay valid.
"""

from __future__ import annotations

import re

REMOVED = "[removed]"
_SENTENCE = re.compile(r"[^.!?\n]*\[removed\][^.!?\n]*[.!?]?")
_SPACES = re.compile(r"[ \t]{2,}")


def drop_redacted_sentences(text: str) -> str:
    """``text`` without the sentences that contain ``[removed]``."""
    if REMOVED not in text:
        return text
    return _SPACES.sub(" ", _SENTENCE.sub("", text)).strip()
