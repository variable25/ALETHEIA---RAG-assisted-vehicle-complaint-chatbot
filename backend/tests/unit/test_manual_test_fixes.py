"""Fixes from the December 2026 manual test: follow-ups, short make names, removed contacts, make menu."""

from __future__ import annotations

import time

from aletheia_api.generation.redacted import drop_redacted_sentences
from aletheia_api.generation.selection import Selection, selection_text
from aletheia_api.generation.topic import introduces_new_terms
from aletheia_api.repositories.record_repo import FilterCount, FilterCounts
from aletheia_api.retrieval.vehicle import VehicleCatalog
from aletheia_api.services.records import MIN_MAKE_RECORDS, RecordsService

CATALOG = VehicleCatalog(
    [
        ("MERCEDES-BENZ", "GLE 350"),
        ("MERCEDES-MAYBACH", "S580"),
        ("VOLKSWAGEN", "ID.4"),
        ("CHEVROLET", "BOLT EV"),
        ("LAND ROVER", "RANGE ROVER SPORT"),
        ("BMW", "M240I"),
    ]
)


def test_FR_RET_05_a_rewrite_keeps_a_make_of_the_history_when_the_history_also_names_a_longer_make() -> None:
    history = (
        "User: Give me all Mercedes-Benz recalls for model year 2021\n"
        "Assistant: Recall 21V058000 covers Mercedes-Benz and Mercedes-Maybach models."
    )
    rewrite = "Give me all Mercedes-Benz recalls for model year 2022"
    assert introduces_new_terms(rewrite, "and for 2022?", history, CATALOG) is False


def test_FR_RET_05_a_rewrite_that_invents_a_make_is_still_rejected() -> None:
    history = "User: Give me all Mercedes-Benz recalls for 2021\nAssistant: Recall 21V058000 ..."
    assert introduces_new_terms("Give me all BMW recalls for 2022", "and for 2022?", history, CATALOG) is True


def test_FR_RET_02_short_make_names_are_written_out() -> None:
    assert CATALOG.find_make("Welche Rückrufe gibt es für den VW ID.4 2023?") == "VOLKSWAGEN"
    assert CATALOG.find_make("chevy bolt fires") == "CHEVROLET"
    assert CATALOG.find_make("Mercedes GLE recalls") == "MERCEDES-BENZ"
    assert CATALOG.find_make("Mercedes-Maybach recalls") == "MERCEDES-MAYBACH"
    assert CATALOG.find_make("Range Rover Sport complaints") == "LAND ROVER"
    found = CATALOG.find("VW ID.4 2023")
    assert found is not None and (found.make, found.model) == ("VOLKSWAGEN", "ID.4")


def test_FR_RET_05_the_same_make_under_a_short_name_is_not_new() -> None:
    history = "User: Recalls for the VW ID.4 2021?\nAssistant: ..."
    rewrite = "Recalls for the Volkswagen ID.4 2023"
    assert introduces_new_terms(rewrite, "and 2023?", history, CATALOG) is False


def test_FR_GEN_06_the_note_names_no_make_when_the_question_names_none() -> None:
    text = selection_text("en", 3, 800, Selection(None, None, 2023, 2023, "recall"), "")
    assert text.startswith("This answer cites 3 of the 800 recalls in the data for model year 2023.")


def test_NFR_PRIV_03_sentences_with_a_removed_contact_are_dropped() -> None:
    text = (
        "Dealers will replace the latch. Owners may contact Ford customer service at [removed]. "
        "Free of charge."
    )
    assert drop_redacted_sentences(text) == "Dealers will replace the latch. Free of charge."
    assert drop_redacted_sentences("Call [removed]") == ""
    assert drop_redacted_sentences("Nothing removed here.") == "Nothing removed here."


class _Records:
    def get_record(self, record_id: str) -> None:
        return None

    def filter_counts(self, make: str | None = None) -> FilterCounts:
        return FilterCounts(
            makes=[FilterCount("FORD", "Ford", 26633), FilterCount("FOX FACTORY", "Fox Factory", 1)],
            models=[],
            years=[],
            components=[],
        )


async def test_FR_UI_06_the_make_menu_hides_makes_with_very_few_records() -> None:
    service = RecordsService(_Records(), lambda: None, time.monotonic)
    options = await service.filters(None)
    assert [m.value for m in options.makes] == ["FORD"]
    assert MIN_MAKE_RECORDS == 10
