"""Conversation memory for follow-ups (FR-RET-05): topic of a question, merging, wording, completing."""

from __future__ import annotations

from aletheia_api.generation.memory import Topic, complete, conversation_topic, describe, merge, topic_of
from aletheia_api.repositories.conversation_repo import Turn
from aletheia_api.retrieval.vehicle import VehicleCatalog

CATALOG = VehicleCatalog([("HONDA", "CIVIC"), ("HONDA", "CR-V"), ("TOYOTA", "CAMRY"), ("FORD", "F-150")])


def test_FR_RET_05_topic_of_a_question_names_vehicle_years_and_kind() -> None:
    assert topic_of("Honda Civic recalls 2020 to 2022", CATALOG) == Topic(
        "HONDA", "CIVIC", 2020, 2022, "recall"
    )
    assert topic_of("complaints about the F-150", CATALOG) == Topic("FORD", "F-150", None, None, "complaint")
    assert topic_of("I meant the Civic", CATALOG) == Topic("HONDA", "CIVIC")
    assert topic_of("and for 2022?", CATALOG) == Topic(year_from=2022, year_to=2022)


def test_FR_RET_05_a_question_changes_only_what_it_names() -> None:
    before = Topic("HONDA", "CIVIC", 2021, 2021, "recall")
    assert merge(before, Topic(year_from=2022, year_to=2022)) == Topic("HONDA", "CIVIC", 2022, 2022, "recall")
    assert merge(before, Topic(kind="complaint")) == Topic("HONDA", "CIVIC", 2021, 2021, "complaint")
    assert merge(before, Topic(make="TOYOTA")) == Topic(
        "TOYOTA", None, 2021, 2021, "recall"
    )  # new make, no Civic
    assert merge(before, Topic(make="HONDA", model="CR-V")) == Topic("HONDA", "CR-V", 2021, 2021, "recall")


def test_FR_RET_05_the_topic_follows_the_rewritten_questions_of_the_conversation() -> None:
    turns = [
        Turn("Honda recalls 2021", "…", "en"),
        Turn("and 2022?", "…", "en", "Honda recalls for model year 2022"),
        Turn("I meant the Civic", "…", "en"),
    ]
    assert conversation_topic(turns, CATALOG) == Topic("HONDA", "CIVIC", 2022, 2022, "recall")


def test_FR_RET_05_topics_are_worded_in_the_answer_language() -> None:
    topic = Topic("HONDA", "CR-V", 2020, 2022, "complaint")
    assert describe(topic, "en") == "Honda CR-V, model years 2020-2022, complaints"
    assert describe(topic, "de") == "Honda CR-V, Modelljahre 2020-2022, Beschwerden"
    assert describe(Topic(), "en") == ""


def test_FR_RET_05_complete_adds_only_what_the_question_misses() -> None:
    turns = [Turn("Honda Civic recalls 2021", "…", "en")]
    assert complete("and 2023?", "and 2023?", turns, CATALOG, "en") == "and 2023? (Honda Civic, recalls)"
    full = "Honda Civic recalls for 2023"
    assert complete(full, "and 2023?", turns, CATALOG, "en") == full
    assert complete("anything?", "anything?", [], CATALOG, "en") == "anything?"  # no conversation, no change


def test_FR_RET_05_a_rewrite_that_contradicts_the_message_is_not_usable() -> None:
    from aletheia_api.generation.memory import usable

    turns = [Turn("Welche Rückrufe gibt es für den Honda Civic 2021?", "Rückruf 21V215000 [1].", "de")]
    assert usable("Gibt es Rückrufe für den Honda Civic 2023?", "und im 2023", turns, CATALOG)
    assert not usable(
        "Rückruf für den Honda Civic 2021 auch im 2023?", "und im 2023", turns, CATALOG
    )  # 2 years
    assert not usable(
        "Beschwerden zum Rückruf 21V215000?", "nur Beschwerden", turns, CATALOG
    )  # still recalls
    assert not usable("Recall 21V215000 covers the Civic [1]. Show me more", "show me more", turns, CATALOG)
    assert not usable("Toyota Camry recalls 2021", "and 2022?", turns, CATALOG)  # another make
