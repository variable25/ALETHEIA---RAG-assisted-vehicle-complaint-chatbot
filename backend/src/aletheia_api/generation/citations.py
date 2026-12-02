"""Citation markers ``[n]`` in an answer (FR-GEN-02).

Only the extraction lives here. Dropping invalid numbers, regenerating and removing sentences is
FR-GEN-03 (BE-10), which builds on ``find_markers``.
"""

from __future__ import annotations

import re

_MARKER = re.compile(r"\[(\d{1,3})\]")


def find_markers(text: str) -> list[int]:
    """Citation numbers in order of first appearance, without duplicates."""
    seen: list[int] = []
    for match in _MARKER.finditer(text):
        n = int(match.group(1))
        if n not in seen:
            seen.append(n)
    return seen
