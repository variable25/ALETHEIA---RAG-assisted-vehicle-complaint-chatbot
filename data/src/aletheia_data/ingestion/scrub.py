"""PII scrub hook (NFR-PRIV-03). DATA-06 fills this in.

``scrub_text`` is applied to every free-text field (complaint narrative; recall defect, consequence and
remedy) **before** the record body text and content hash are built, so stored text, chunks and embeddings
never contain what was removed. It is the identity function until DATA-06 replaces e-mail addresses and
phone numbers with ``[removed]`` and counts the replacements.
"""

from __future__ import annotations

from collections.abc import Callable

Scrubber = Callable[[str], str]
"""``text -> text``. A scrubber must be deterministic: the same input always gives the same output."""


def scrub_text(text: str) -> str:
    """Remove personal data from free text. Placeholder: returns ``text`` unchanged (see DATA-06)."""
    return text
