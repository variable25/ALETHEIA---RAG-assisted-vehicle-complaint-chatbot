"""The note that says an answer shows only a selection of the matching records (FR-GEN-06)."""

from __future__ import annotations

import pytest
from aletheia_api.generation.selection import Selection, SelectionNote, resolve_selection, selection_text
from aletheia_api.retrieval.models import Filters
from aletheia_api.retrieval.vehicle import VehicleCatalog, asked_kind, find_year

PAIRS = [("MERCEDES-BENZ", "GLC"), ("MERCEDES-BENZ", "G 550"), ("FORD", "F-150"), ("TESLA", "MODEL 3")]
CATALOG = VehicleCatalog(PAIRS)
DASH = chr(0x2013)  # en dash in year ranges
QUESTION = "give me the recall data of all mercedes benz cars in 2021"


def test_FR_GEN_06_a_make_without_a_model_is_found_in_the_question() -> None:
    assert CATALOG.find_make("Alle Mercedes-Benz Rückrufe") == "MERCEDES-BENZ"
    assert CATALOG.find_make("what is a good car?") is None
    assert find_year("in 2021 and 2022") == 2021
    assert find_year("in 1999") is None


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("all recalls", "recall"),
        ("Welche Rückrufe gibt es?", "recall"),
        ("what do owners complain about", "complaint"),
        ("Beschwerden zum Ford", "complaint"),
        ("recalls and complaints", None),
        ("tell me about the Ford", None),
    ],
)
def test_FR_GEN_06_the_asked_kind_is_recall_complaint_or_both(question: str, kind: str | None) -> None:
    assert asked_kind(question) == kind


def test_FR_GEN_06_selection_comes_from_the_question_when_there_are_no_filters() -> None:
    assert resolve_selection((QUESTION,), Filters(), CATALOG) == Selection(
        "MERCEDES-BENZ", None, 2021, 2021, "recall"
    )


def test_FR_GEN_06_the_filters_win_over_the_question_and_a_named_model_is_kept() -> None:
    chosen = resolve_selection(
        ("Ford F-150 recalls in 2021",), Filters(year_from=2020, year_to=2022), CATALOG
    )
    assert chosen == Selection("FORD", "F-150", 2020, 2022, "recall")
    own = resolve_selection((QUESTION,), Filters(make="TESLA"), CATALOG)
    assert own is not None and own.make == "TESLA" and own.model is None


def test_FR_GEN_06_no_make_and_no_year_means_nothing_to_count() -> None:
    assert resolve_selection(("which recalls are open?",), Filters(), CATALOG) is None
    assert resolve_selection((QUESTION,), Filters(components=["BRAKES"]), CATALOG) is None


def test_FR_GEN_06_english_note_is_a_template_sentence() -> None:
    sel = Selection("MERCEDES-BENZ", None, 2021, 2021, "recall")
    assert selection_text("en", 3, 93, sel, "Mercedes-Benz") == (
        "This answer cites 3 of the 93 recalls in the data for Mercedes-Benz model year 2021. "
        "Add a model or component to narrow it down."
    )


def test_FR_GEN_06_german_note_is_a_template_sentence() -> None:
    sel = Selection("MERCEDES-BENZ", None, 2021, 2021, "recall")
    assert selection_text("de", 3, 93, sel, "Mercedes-Benz") == (
        "Diese Antwort nennt 3 der 93 erfassten Rückrufe für Mercedes-Benz Modelljahr 2021. "
        "Mit Modell oder Komponente lässt sich die Auswahl eingrenzen."
    )


def test_FR_GEN_06_year_ranges_models_and_both_kinds_are_worded() -> None:
    sel = Selection("FORD", "F-150", 2020, 2022, None)
    text = selection_text("en", 2, 40, sel, "Ford")
    assert f"records in the data for Ford F-150 model years 2020{DASH}2022." in text
    assert f"Modelljahre 2020{DASH}2022" in selection_text("de", 2, 40, sel, "Ford")
    assert "model year 2021 or later" in selection_text(
        "en", 1, 5, Selection(None, None, 2021, None, None), ""
    )


class Counter:
    def __init__(self, total: int, boom: bool = False) -> None:
        self.total, self.boom, self.calls = total, boom, []

    def __call__(
        self,
        make: str | None,
        model: str | None,
        year_from: int | None,
        year_to: int | None,
        kind: str | None,
    ) -> tuple[int, str | None, str | None]:
        self.calls.append((make, model, year_from, year_to, kind))
        if self.boom:
            raise RuntimeError("db down")
        return self.total, "Mercedes-Benz", None


async def note(
    counter: Counter, cited: list[str], language: str = "en", question: str = QUESTION
) -> str | None:
    return await SelectionNote(lambda: CATALOG, counter).note(  # type: ignore[arg-type]
        (question, ""),
        Filters(),
        language,
        cited,  # type: ignore[arg-type]
    )


async def test_FR_GEN_06_note_is_added_when_more_records_match_than_the_answer_cites() -> None:
    counter = Counter(93)
    text = await note(counter, ["recall:21V354000", "recall:22V680000", "recall:21V354000"])
    assert text == (
        "This answer cites 2 of the 93 recalls in the data for Mercedes-Benz model year 2021. "
        "Add a model or component to narrow it down."
    )
    assert counter.calls == [("MERCEDES-BENZ", None, 2021, 2021, "recall")]


async def test_FR_GEN_06_note_is_in_the_answer_language() -> None:
    text = await note(Counter(93), ["recall:21V354000"], "de", "Alle Rückrufe von Mercedes Benz 2021")
    assert text is not None and text.startswith("Diese Antwort nennt 1 der 93 erfassten Rückrufe")


async def test_FR_GEN_06_no_note_when_the_answer_cites_every_matching_record() -> None:
    assert await note(Counter(2), ["recall:A", "recall:B"]) is None


async def test_FR_GEN_06_no_note_when_no_record_of_the_asked_kind_is_cited() -> None:
    assert await note(Counter(10), ["complaint:1"]) is None


async def test_FR_GEN_06_only_cited_records_of_the_asked_kind_are_counted_as_shown() -> None:
    text = await note(Counter(10), ["recall:A", "complaint:1", "complaint:2"])
    assert text is not None and text.startswith("This answer cites 1 of the 10 recalls")


async def test_FR_GEN_06_no_count_without_a_make_or_a_year() -> None:
    counter = Counter(500)
    assert await note(counter, ["recall:A"], question="which recalls are the worst?") is None
    assert counter.calls == []


async def test_FR_GEN_06_a_failing_count_never_breaks_the_answer() -> None:
    assert await note(Counter(93, boom=True), ["recall:A"]) is None
