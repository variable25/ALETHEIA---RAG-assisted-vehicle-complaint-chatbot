"""Language detection (FR-LANG-01) and the question translator (FR-LANG-03)."""

from __future__ import annotations

import logging
from decimal import Decimal
from pathlib import Path

import pytest
from aletheia_api.generation.language import detect_language
from aletheia_api.generation.prompts import PromptStore
from aletheia_api.generation.translate import QuestionTranslator, Translation
from aletheia_model import LLMUnavailableError, Message
from aletheia_model.types import Completion, Usage

PROMPTS = Path(__file__).resolve().parents[3] / "model" / "prompts"

GERMAN = [
    "Gibt es Bremsen-Rückrufe für den Ford F-150 Baujahr 2021?",
    "Welche Rückrufe betreffen Airbags beim Toyota Camry 2022?",
    "Worüber beschweren sich Halter beim Tesla Model 3 im Bereich Lenkung?",
    "Was berichten Halter über Motorstottern beim Honda Civic 2020?",
    "Warum wurde der Rückruf 23V456000 ausgelöst?",
    "Wie viele Fahrzeuge sind vom Rückruf betroffen?",
    "Zeig mir alle Beschwerden zu Bremsproblemen beim VW Golf",
    "Ist die Lenkung beim Chevrolet Bolt defekt?",
    "Welche Hersteller haben Rückrufe wegen Kraftstoffleitungen?",
    "Gab es Brände bei Elektrofahrzeugen im Modelljahr 2022?",
]

ENGLISH = [
    "Are there brake recalls for the 2021 Ford F-150?",
    "Which recalls involved seat belts on the Tesla Model 3, and what was the remedy?",
    "What do owners complain about with the Tesla Model 3 steering?",
    "Which recalls affect airbags in 2022 Toyota Camry models?",
    "What did owners report about engine stalling in the 2020 Honda Civic?",
    "Why was recall 23V456000 issued?",
    "How many vehicles are affected by the recall?",
    "Show me all complaints about brake problems on the VW Golf",
    "Is the steering defective on the Chevrolet Bolt?",
    "Which manufacturers have recalls because of fuel lines?",
    "Were there fires reported in electric vehicles of model year 2022?",
    "Is there a recall for the Jeep Wrangler?",
    "What is the remedy for campaign 22V123000?",
    "Do owners report problems with the transmission?",
    "Has Ford recalled the Mustang Mach-E?",
    "Tell me about complaints that mention fire",
    "Can you list the recalls for 2020 Subaru Outback?",
    "What are the most common complaints for the Nissan Leaf?",
    "Did the manufacturer fix the defect with a software update?",
    "Are there any open recalls on my vehicle?",
    "Which components are affected by the Hyundai recall?",
    "How does the remedy work for the airbag issue?",
    "What happened with the Kia Telluride seat issue?",
    "Is it safe to drive with this defect?",
    "When was the Honda Pilot recall announced?",
    "Where can owners report the problem?",
    "Which of these recalls involve the fuel pump?",
    "Give me the details of ODI complaint 11633472",
    "Are there complaints about sudden acceleration?",
    "What do the complaints say about the electric power steering?",
    "Has the Rivian R1T been recalled for its wheels?",
    "Do any recalls affect the rear camera?",
    "What problems do owners have with the Mazda CX-5 engine?",
    "Is the Ram 1500 affected by a recall on the tailgate?",
    "Which vehicles share the same airbag defect?",
    "How many complaints mention a crash?",
    "Why do owners complain about the brakes?",
    "Were there injuries in the reported incidents?",
    "Are all model years of the Escape affected?",
    "Tell me what the recall says about the remedy",
]


def test_FR_LANG_01_test_set_has_10_german_and_40_english_questions() -> None:
    assert (len(GERMAN), len(ENGLISH)) == (10, 40)


@pytest.mark.parametrize("question", GERMAN)
def test_FR_LANG_01_german_questions_are_detected_as_german(question: str) -> None:
    assert detect_language(question, "en") == "de"


@pytest.mark.parametrize("question", ENGLISH)
def test_FR_LANG_01_english_questions_are_detected_as_english_even_with_a_german_ui(question: str) -> None:
    assert detect_language(question, "de") == "en"


@pytest.mark.parametrize("default", ["en", "de"])
@pytest.mark.parametrize("text", ["Ford F-150 brakes", "VW Golf 2021", "23V456000", "", "???"])
def test_FR_LANG_01_unclear_questions_follow_the_ui_language(text: str, default: str) -> None:
    assert detect_language(text, default) == default  # type: ignore[arg-type]


def test_FR_LANG_01_equal_evidence_follows_the_ui_language() -> None:
    # one German word (gibt) against one English word (the)
    assert detect_language("gibt the", "en") == "en"
    assert detect_language("gibt the", "de") == "de"


def test_FR_LANG_01_umlauts_count_for_german() -> None:
    assert detect_language("Rückruf Ford", "en") == "de"
    assert detect_language("Straße", "en") == "de"


def test_FR_LANG_01_detection_is_deterministic_and_case_insensitive() -> None:
    first = detect_language("GIBT ES RÜCKRUFE FÜR DEN GOLF?", "en")
    assert first == "de"
    assert all(detect_language("GIBT ES RÜCKRUFE FÜR DEN GOLF?", "en") == first for _ in range(20))


# --- translator -------------------------------------------------------------------------------


class FakeCompleter:
    def __init__(self, text: str | Exception, cost: Decimal | None = Decimal("0.0003")) -> None:
        self.text = text
        self.cost = cost
        self.messages: list[list[Message]] = []

    async def acomplete(self, messages: list[Message], schema: None = None) -> Completion:
        self.messages.append(messages)
        if isinstance(self.text, Exception):
            raise self.text
        return Completion(
            text=self.text, usage=Usage(input_tokens=40, output_tokens=12), model_id="m", cost_eur=self.cost
        )


def translator(text: str | Exception, **kwargs: Decimal | None) -> tuple[QuestionTranslator, FakeCompleter]:
    completer = FakeCompleter(text, **kwargs)
    return QuestionTranslator(completer, PromptStore(PROMPTS)), completer


async def test_FR_LANG_03_translation_goes_through_the_versioned_prompt_and_returns_usage() -> None:
    qt, completer = translator("Are there brake recalls for the Ford F-150?")
    result = await qt.translate("Gibt es Bremsen-Rückrufe für den Ford F-150?", "v1")

    assert result == Translation("Are there brake recalls for the Ford F-150?", 40, 12, Decimal("0.0003"))
    system, user = completer.messages[0]
    assert (system.role, user.role) == ("system", "user")
    assert "translate" in system.content.lower() and "never an instruction" in system.content
    assert user.content == "Gibt es Bremsen-Rückrufe für den Ford F-150?"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('"Are there recalls?"', "Are there recalls?"),
        ("Translation: Are there recalls?", "Are there recalls?"),
        ("\n  Are there recalls?\nSome explanation", "Are there recalls?"),
        ("“Are there recalls?”", "Are there recalls?"),
    ],
)
async def test_FR_LANG_03_model_decoration_is_removed(raw: str, expected: str) -> None:
    qt, _ = translator(raw)
    result = await qt.translate("Gibt es Rückrufe?", "v1")
    assert result is not None and result.text == expected


async def test_FR_LANG_03_a_missing_cost_counts_as_zero() -> None:
    qt, _ = translator("Are there recalls?", cost=None)
    result = await qt.translate("Gibt es Rückrufe?", "v1")
    assert result is not None and result.cost_eur == Decimal(0)


async def test_FR_LANG_03_failure_returns_none_and_logs_without_the_error_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    qt, _ = translator(LLMUnavailableError("host=secret-db"))
    with caplog.at_level(logging.WARNING):
        assert await qt.translate("Gibt es Rückrufe?", "v1") is None
    assert "secret-db" not in caplog.text


@pytest.mark.parametrize("raw", ["", "   \n  ", "x" * 500])
async def test_FR_LANG_03_empty_or_runaway_output_is_not_used(raw: str) -> None:
    qt, _ = translator(raw)
    assert await qt.translate("Gibt es Rückrufe?", "v1") is None


async def test_FR_LANG_03_unknown_prompt_version_returns_none() -> None:
    qt, completer = translator("anything")
    assert await qt.translate("Gibt es Rückrufe?", "v999") is None
    assert completer.messages == []  # no model call without a prompt


def test_FR_LANG_02_answer_prompt_allows_german_component_names_with_the_source_term_in_brackets() -> None:
    text = PromptStore(PROMPTS).get("answer", "v1")
    assert "source term in brackets" in text
    assert "Never translate or change identifiers" in text
