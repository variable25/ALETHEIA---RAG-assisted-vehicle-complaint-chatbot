"""Question-first follow-ups: the scenarios from the BMW manual test (FR-RET-05, FR-GEN-04, FR-GEN-06).

* plurals and possessives name a make ("bmws", "BMW's", "Teslas")
* only the user's words set the topic; an answer's details count only when the message points back
* the question wins over the filter chips, for that question only, and says so
* a refusal says why when a filter or the data's years blocked the question
* "how many" is counted in the database, by model year or by report year as the wording says
"""

from __future__ import annotations

from aletheia_api.generation.count import CountQuery, by_report_date, count_query, count_text
from aletheia_api.generation.memory import Topic, complete, conversation_topic, points_back, usable
from aletheia_api.generation.refusal import suggestions
from aletheia_api.generation.scope import override_note, question_filters, refusal_reasons
from aletheia_api.repositories.chunk_repo import CountFacts
from aletheia_api.repositories.conversation_repo import Turn
from aletheia_api.retrieval.models import Filters
from aletheia_api.retrieval.vehicle import VehicleCatalog, display_name

CATALOG = VehicleCatalog(
    [("BMW", "X3"), ("BMW", "330I"), ("BMW", "M340I"), ("TESLA", "MODEL 3"), ("HONDA", "CIVIC")]
)
BMW_2021 = Turn(
    "BMW complaints 2021",
    "Owners of the 2021 BMW 330i and M340i report a stalling engine [1].",
    "en",
)


# --- plurals, possessives and casing ------------------------------------------------------------


def test_FR_RET_05_plurals_and_possessives_name_the_make_in_any_case() -> None:
    for text in ("how many bmws were recalled", "BMW's recalls", "any Teslas?", "bmw complaints", "BMWS"):
        assert CATALOG.find_make(text) in {"BMW", "TESLA"}, text


def test_FR_RET_05_a_short_word_ending_in_s_is_not_cut() -> None:
    assert CATALOG.find_make("any gas issues?") is None


def test_FR_GEN_04_suggestions_keep_short_makes_upper_case() -> None:
    assert display_name("BMW") == "BMW"
    assert display_name("MERCEDES-BENZ") == "Mercedes-Benz"
    assert suggestions("en", Filters(make="bmw"), [])[0] == "Are there recalls for the BMW vehicles?"


# --- only the user's words set the topic -------------------------------------------------------


def test_FR_RET_05_models_named_only_in_an_answer_do_not_narrow_the_topic() -> None:
    assert conversation_topic([BMW_2021], CATALOG) == Topic("BMW", None, 2021, 2021, "complaint")


def test_FR_RET_05_and_2022_after_bmw_complaints_2021_searches_all_bmw() -> None:
    assert not usable("BMW 330i and M340i complaints 2022", "and 2022?", [BMW_2021], CATALOG)
    searched = complete("and 2022?", "and 2022?", [BMW_2021], CATALOG, "en")
    assert searched == "and 2022? (BMW, complaints)"


def test_FR_RET_05_a_message_that_points_back_may_use_the_answers_details() -> None:
    assert points_back("what about the second one?")
    assert points_back("Warum?")
    assert not points_back("and 2022?")
    assert usable("BMW M340i complaints 2021", "tell me more about the second one", [BMW_2021], CATALOG)


def test_FR_RET_05_a_starter_has_no_year_and_a_follow_up_keeps_the_previous_year() -> None:
    first = Turn("how many bmws were recalled in 2022", "Counted in the data: 41 recalls.", "en")
    assert complete("and complaints?", "and complaints?", [first], CATALOG, "en") == (
        "and complaints? (BMW, model year 2022)"
    )


# --- the question wins over the filter chips (one-off) -----------------------------------------

X3_FILTER = Filters(make="BMW", model="X3", year_from=2021, year_to=2022)


def test_FR_RET_01_a_year_in_the_question_wins_over_the_filter_years() -> None:
    override = question_filters(X3_FILTER, Topic(year_from=2023, year_to=2023, kind="recall"))
    assert override.filters == Filters(make="BMW", model="X3", year_from=2023, year_to=2023)
    assert override_note(override, "en") == (
        "Searched model year 2023 instead of your filter (model years 2021-2022), for this question only."
    )
    assert "statt Ihres Filters" in (override_note(override, "de") or "")


def test_FR_RET_01_another_make_in_the_question_replaces_make_and_model_of_the_filter() -> None:
    override = question_filters(X3_FILTER, Topic(make="TESLA", model="MODEL 3"))
    assert (override.filters.make, override.filters.model) == ("TESLA", "MODEL 3")
    assert override.filters.year_from == 2021  # the years were not contradicted
    assert override_note(override, "en") == (
        "Searched Tesla Model 3 instead of your filter (BMW X3), for this question only."
    )


def test_FR_RET_01_a_question_that_agrees_with_the_filter_changes_nothing() -> None:
    for asked in (Topic(make="BMW"), Topic(year_from=2021, year_to=2022), Topic()):
        override = question_filters(X3_FILTER, asked)
        assert override.filters == X3_FILTER and override.searched is None
        assert override_note(override, "en") is None


def test_FR_RET_01_a_year_without_a_year_filter_is_not_an_override() -> None:
    override = question_filters(Filters(make="BMW"), Topic(year_from=2023, year_to=2023))
    assert override.searched is None


def test_FR_RET_05_memory_does_not_add_what_the_filter_already_searches() -> None:
    searched = complete("and 2022?", "and 2022?", [BMW_2021], CATALOG, "en", Filters(make="BMW"))
    assert searched == "and 2022? (complaints)"


# --- refusals that say why --------------------------------------------------------------------


def test_FR_GEN_04_a_year_outside_the_data_is_named() -> None:
    reasons = refusal_reasons("BMW recalls 2018?", Filters(), False, None, "en")
    assert reasons == ["2018 is outside the data, which covers model years 2019 to 2025."]


def test_FR_GEN_04_an_active_filter_is_named_with_how_to_clear_it() -> None:
    reasons = refusal_reasons("seat problems?", X3_FILTER, False, None, "en")
    assert reasons == [
        "Only records within your filter (BMW X3, model years 2021-2022) were searched. "
        "Clear the filter to search everything."
    ]
    assert "Ohne Filter" in refusal_reasons("Sitze?", X3_FILTER, False, None, "de")[0]


def test_FR_GEN_04_no_filter_and_years_in_range_give_no_reason() -> None:
    assert refusal_reasons("BMW recalls 2022?", Filters(), False, None, "en") == []
    assert refusal_reasons("recalls 2023?", X3_FILTER, True, None, "en") == []  # the note says it


# --- how many: counted in the database ---------------------------------------------------------


def test_FR_GEN_06_recalled_in_2022_counts_by_report_year() -> None:
    asked = "how many bmws were recalled in the year 2022"
    assert by_report_date(asked)
    assert count_query(asked, asked, Filters(), CATALOG) == CountQuery(
        "BMW", None, None, None, 2022, 2022, "recall"
    )


def test_FR_GEN_06_a_plain_year_is_the_model_year() -> None:
    asked = "How many BMW recalls are there for 2022?"
    query = count_query(asked, asked, Filters(), CATALOG)
    assert query == CountQuery("BMW", None, 2022, 2022, None, None, "recall", years_from_question=True)
    assert not by_report_date("how many recalls for model year 2022 were reported")


def test_FR_GEN_06_a_question_without_how_many_is_not_counted() -> None:
    assert count_query("BMW recalls 2022", "BMW recalls 2022", Filters(), CATALOG) is None


def test_FR_GEN_06_count_sentence_states_campaigns_vehicles_and_the_meaning_of_the_year() -> None:
    facts = CountFacts(41, 0, 123456, "BMW", None)
    by_date = count_text(CountQuery("BMW", None, None, None, 2022, 2022, "recall"), facts, "en")
    assert by_date == (
        "Counted in the data: 41 recalls for BMW, reported in 2022; those recalls list 123,456 potentially "
        "affected vehicles in total (whole campaigns). Counted by the year the record was reported, not the "
        "model year."
    )
    model_year = CountQuery("BMW", None, 2022, 2022, None, None, "recall", years_from_question=True)
    text = count_text(model_year, facts, "de") or ""
    assert text.startswith(
        "Gezählt in den Daten: 41 Rückrufe für BMW, Modelljahr 2022; diese Rückrufe nennen insgesamt 123.456"
    )
    assert "zurückgerufen 2022" in text


def test_FR_GEN_06_both_kinds_are_counted_when_the_question_names_neither() -> None:
    text = count_text(
        CountQuery("BMW", "X3", None, None, None, None, None), CountFacts(3, 1, 0, "BMW", "X3"), "en"
    )
    assert text == "Counted in the data: 3 recalls and 1 complaint for BMW X3."


def test_FR_GEN_06_nothing_counted_gives_no_sentence() -> None:
    assert (
        count_text(
            CountQuery("BMW", None, None, None, None, None, None), CountFacts(0, 0, 0, None, None), "en"
        )
        is None
    )
