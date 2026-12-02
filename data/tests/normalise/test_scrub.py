"""Tests for the PII scrub of free text (NFR-PRIV-03)."""

from __future__ import annotations

import pytest
from aletheia_data.ingestion.scrub import (
    REMOVED,
    PiiScrubber,
    scrub_text,
    scrub_text_counting,
)


@pytest.mark.parametrize(
    "text",
    [
        "Write to john.doe+x@mail.example.com now",
        "contact: Max_Mustermann@web.de.",
        "O'Brien@dealer.co.uk replied",
    ],
)
def test_NFR_PRIV_03_emails_are_removed(text: str) -> None:
    result, count = scrub_text_counting(text)
    assert "@" not in result
    assert REMOVED in result
    assert count == 1


@pytest.mark.parametrize(
    "text",
    [
        "(555) 234-5678",
        "555-234-5678",
        "555.234.5678",
        "1-800-555-1234",
        "+49 170 1234567",
        "+44 (0)20 7946 0958",
        "0049 170 1234567",
        "555-234-5678 ext. 123",
    ],
)
def test_NFR_PRIV_03_phone_numbers_are_removed(text: str) -> None:
    result, count = scrub_text_counting(f"Call me: {text} today")
    assert result == f"Call me: {REMOVED} today"
    assert count == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("phone number: 2815551234 thanks", f"phone number: {REMOVED} thanks"),
        ("Tel. 0170 1234567", f"Tel. {REMOVED}"),
        ("Handy: 030/1234567", f"Handy: {REMOVED}"),
        ("please call 555-1234", f"please call {REMOVED}"),
    ],
)
def test_NFR_PRIV_03_numbers_after_a_phone_word_keep_the_context_word(text: str, expected: str) -> None:
    assert scrub_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Odometer @ 45,000 miles",
        "Picked up @ 3pm for $19.99",
        "VIN 1FTFW1E50MFA12345 and campaign 23V456000",
        "Manufacturer campaign 2022030003 applies",
        "Dated 05/15/2024 and 2024-05-15",
        "Part number 3000-009-555-123-4567",
        "Tire pressure 35 psi, 2021 model",
        "[XXX]@gmail.com",
        "Nothing here at all.",
        "",
    ],
)
def test_NFR_PRIV_03_non_pii_is_left_alone(text: str) -> None:
    assert scrub_text_counting(text) == (text, 0)


def test_NFR_PRIV_03_scrub_is_idempotent() -> None:
    text = "jo@example.com, (555) 234-5678, phone: 2815551234, +49 170 1234567"
    once, count = scrub_text_counting(text)
    assert count == 4
    assert scrub_text_counting(once) == (once, 0)


def test_NFR_PRIV_03_toll_free_numbers_can_be_kept() -> None:
    text = "NHTSA hotline 1-888-327-4236 and dealer (555) 234-5678"
    kept, count = scrub_text_counting(text, keep_toll_free=True)
    assert "1-888-327-4236" in kept
    assert count == 1
    assert scrub_text_counting(text)[1] == 2


def test_NFR_PRIV_03_pii_scrubber_keeps_a_running_total_and_resets() -> None:
    scrubber = PiiScrubber()
    assert scrubber("a@b.com") == REMOVED
    assert scrubber("call 555-234-5678") == f"call {REMOVED}"
    assert scrubber("clean") == "clean"
    assert scrubber.replacements == 2
    scrubber.reset()
    assert scrubber.replacements == 0
