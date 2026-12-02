"""Campaign number detection in questions (FR-RET-02 AC 1)."""

from __future__ import annotations

import pytest
from aletheia_api.retrieval.campaign import extract_campaign_numbers


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("recall 23V456000", ["23V456000"]),
        ("What is recall 23v456000 about?", ["23V456000"]),
        ("Was ist 24E012000?", ["24E012000"]),
        ("campaign 23V-456 and 22V123000", ["23V456000", "22V123000"]),
        ("23V456000, 23V456000", ["23V456000"]),
        ("brakes on a 2021 Ford F-150", []),
        ("complaint 11633472", []),
        ("A23V456000B", []),  # glued to other letters or digits: not a campaign number
        ("23V4560001", []),
    ],
)
def test_FR_RET_02_campaign_number_detection(question: str, expected: list[str]) -> None:
    assert extract_campaign_numbers(question) == expected


def test_FR_RET_02_campaign_numbers_from_several_texts_are_merged_and_capped() -> None:
    found = extract_campaign_numbers("20V111000 21V222000", "21V222000 22V333000 23V444000")
    assert found == ["20V111000", "21V222000", "22V333000"]
