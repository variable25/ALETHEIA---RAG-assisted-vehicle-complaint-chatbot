"""Query router and small-talk templates (FR-GEN-09, D-15)."""

from __future__ import annotations

import pytest
from aletheia_api.generation.router import MAX_LENGTH, classify
from aletheia_api.generation.small_talk import TEMPLATES, small_talk_reply

# --- the three acceptance criteria of FR-GEN-09 -------------------------------------------------


def test_FR_GEN_09_ac1_introduction_is_small_talk() -> None:
    route = classify("Hi, my name is Lena")
    assert route.kind == "small_talk"
    assert route.category == "greeting"


def test_FR_GEN_09_ac2_german_help_question_is_small_talk_in_german() -> None:
    route = classify("Hallo, was kannst du?")
    assert (route.kind, route.category, route.language) == ("small_talk", "help", "de")


def test_FR_GEN_09_ac3_greeting_with_a_real_question_is_a_question() -> None:
    assert classify("Hi, any brake recalls for the 2021 F-150?").kind == "question"


# --- small talk -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "category", "language"),
    [
        ("Hi", "greeting", None),
        ("hello!", "greeting", None),
        ("Hey there", "greeting", None),
        ("Good morning", "greeting", "en"),
        ("Hi Lena", "greeting", None),
        ("I'm Marco", "greeting", "en"),
        ("I am Aylin Demir", "greeting", "en"),
        ("how are you?", "greeting", "en"),
        ("Nice to meet you", "greeting", "en"),
        ("What can you do?", "help", "en"),
        ("who are you", "help", "en"),
        ("Hi, what can you do?", "help", "en"),
        ("help", "help", "en"),
        ("Thanks!", "thanks", "en"),
        ("thank you very much", "thanks", "en"),
        ("Thx", "thanks", "en"),
        ("Bye", "goodbye", "en"),
        ("see you later", "goodbye", "en"),
        ("Hallo", "greeting", "de"),
        ("Guten Morgen", "greeting", "de"),
        ("Moin!", "greeting", "de"),
        ("Hallo, ich bin Anna", "greeting", "de"),
        ("Mein Name ist Aylin", "greeting", "de"),
        ("Wie geht's?", "greeting", "de"),
        ("Was kannst du alles?", "help", "de"),
        ("Wer bist du?", "help", "de"),
        ("Danke schön", "thanks", "de"),
        ("Vielen Dank!", "thanks", "de"),
        ("Tschüss", "goodbye", "de"),
        ("Auf Wiedersehen", "goodbye", "de"),
    ],
)
def test_FR_GEN_09_small_talk_is_recognised_with_category_and_language(
    message: str, category: str, language: str | None
) -> None:
    route = classify(message)
    assert route.kind == "small_talk", message
    assert route.category == category
    assert route.language == language


def test_FR_GEN_09_typographic_apostrophe_works() -> None:
    curly = chr(0x2019)
    assert classify(f"I{curly}m Marco").kind == "small_talk"
    assert classify(f"Wie geht{curly}s?").kind == "small_talk"


# --- questions (and when unsure: question) ----------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "Are there brake recalls for the Ford F-150?",
        "What do owners complain about with Tesla steering?",
        "Gibt es Rückrufe für den VW Golf?",
        "Welche Beschwerden gibt es zu Airbags?",
        "Thanks, but what recalls exist for Toyota?",
        "Hello recalls",
        "Hi brakes",
        "hi, how are you, and which airbags were recalled",
        "Danke, und was ist mit der Lenkung?",
        "I am worried about airbags",
        "I am looking for brake recalls",
        "Hello 2021",
        "recall 23V456000",
        "help with brake recalls",
        "ok",
        "great",
        "Tell me a joke",
        "What is the weather today?",
        "",
        "   ",
        "?",
    ],
)
def test_FR_GEN_09_questions_and_unsure_messages_are_questions(message: str) -> None:
    assert classify(message).kind == "question", message


def test_FR_GEN_09_long_messages_are_questions() -> None:
    assert classify("hi " + "there " * 20).kind == "question"
    assert len("hi " + "there " * 20) > MAX_LENGTH


def test_FR_GEN_09_a_question_route_has_no_category() -> None:
    route = classify("Which recalls affect the 2022 Camry?")
    assert (route.category, route.language) == (None, None)


# --- templates --------------------------------------------------------------------------------


@pytest.mark.parametrize("language", ["en", "de"])
@pytest.mark.parametrize("category", ["greeting", "help", "thanks", "goodbye"])
def test_FR_GEN_09_every_category_has_a_template_in_both_languages_without_citations(
    language: str, category: str
) -> None:
    text = small_talk_reply(category, language)  # type: ignore[arg-type]
    assert text.strip()
    assert "[1]" not in text and "[2]" not in text


@pytest.mark.parametrize("language", ["en", "de"])
@pytest.mark.parametrize("category", ["greeting", "help"])
def test_FR_GEN_09_greeting_and_help_replies_explain_scope_and_offer_examples(
    language: str, category: str
) -> None:
    text = TEMPLATES[language][category]  # type: ignore[index]
    assert "NHTSA" in text
    assert text.count("\n- ") >= 2  # example questions
    assert "2019" in text and "2025" in text


def test_FR_GEN_09_german_templates_are_german() -> None:
    assert "Rückrufe" in TEMPLATES["de"]["help"]
    assert "Recalls" not in TEMPLATES["de"]["help"]
