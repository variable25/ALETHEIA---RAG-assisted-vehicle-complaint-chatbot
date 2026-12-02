"""Recall campaign numbers in a question (FR-RET-02 AC 1)."""

from __future__ import annotations

import re

# NHTSA campaign numbers: 2-digit year, a type letter (V vehicle, E equipment, T tire, C child
# seat) and a 6-digit serial, e.g. 23V456000 or 24E012000. The short form 23V-456 (serial without
# the trailing part number) is mapped to 23V456000.
_CAMPAIGN = re.compile(
    r"(?<![A-Za-z0-9])(\d{2})([VETC])-?(\d{3})(\d{3})?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
MAX_CANDIDATES = 3


def extract_campaign_numbers(*texts: str) -> list[str]:
    """Campaign numbers found in ``texts``: upper-case, unique, in order of appearance (at most 3)."""
    found: list[str] = []
    for text in texts:
        for year, kind, serial, part in _CAMPAIGN.findall(text):
            number = f"{year}{kind.upper()}{serial}{part or '000'}"
            if number not in found:
                found.append(number)
    return found[:MAX_CANDIDATES]
