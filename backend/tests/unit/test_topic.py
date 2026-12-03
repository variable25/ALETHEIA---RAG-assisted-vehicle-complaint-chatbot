"""Off-topic messages are not rewritten into vehicle questions (FR-GEN-04, FR-RET-05, FR-GEN-02)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from aletheia_api.generation.prompts import PromptStore
from aletheia_api.generation.rewrite import FollowUpRewriter
from aletheia_api.generation.topic import introduces_new_terms, is_off_topic
from aletheia_api.generation.validation import SentenceSplitter, check_sentence
from aletheia_api.repositories.conversation_repo import Turn
from aletheia_model import Message
from aletheia_model.types import Completion, Usage

PROMPTS = Path(__file__).resolve().parents[3] / "model" / "prompts"
HISTORY = [Turn("Ford Mustang 2022 latch complaints", "Complaints about latches [1].", "en")]


@pytest.mark.parametrize(
    "message",
    ["are u interested in football?", "Magst du Fußball?", "What is the weather like?", "Wer bist du?"],
)
def test_FR_GEN_04_off_topic_message_with_history_is_off_topic(message: str) -> None:
    assert is_off_topic(message, True) is True
    assert is_off_topic(message, False) is True


@pytest.mark.parametrize(
    "message",
    [
        "and for 2022?",
        "what about brakes",
        "i asked for all the data",
        "Why?",
        "und für 2023?",
        "Was ist mit Bremsen?",
        "Are there recalls for Tesla?",
        "Gibt es Beschwerden über Airbags?",
    ],
)
def test_FR_RET_05_real_follow_ups_and_vehicle_questions_are_not_off_topic(message: str) -> None:
    assert is_off_topic(message, True) is False


def test_FR_RET_05_without_history_a_short_unrelated_message_is_off_topic() -> None:
    assert is_off_topic("Really?", False) is True
    assert is_off_topic("Really?", True) is False


@pytest.mark.parametrize(
    ("rewrite", "added"),
    [
        ("Ford Mustang 2022 latch complaints for 2023", True),
        ("Ford Mustang 2022 complaints about latches, locks, structure, body, driver assistance", True),
        ("Ford Mustang 2022 brake complaints", True),
        ("Ford Mustang 2022 latch complaints, again", False),
    ],
)
def test_FR_RET_05_rewrite_must_not_add_terms(rewrite: str, added: bool) -> None:
    history = "User: Ford Mustang 2022 latch complaints\nAssistant: Complaints about latches [1]."
    assert introduces_new_terms(rewrite, "and more?", history) is added


class Completer:
    def __init__(self, text: str) -> None:
        self.text = text

    async def acomplete(self, messages: list[Message], schema: None = None) -> Completion:
        return Completion(
            text=self.text, usage=Usage(input_tokens=1, output_tokens=1), model_id="m", cost_eur=Decimal(0)
        )


async def test_FR_RET_05_a_rewrite_that_invents_a_component_list_is_discarded() -> None:
    bad = Completer("Complaints about the 2022 Ford Mustang related to latches, locks, driver assistance?")
    assert await FollowUpRewriter(bad, PromptStore(PROMPTS)).rewrite(HISTORY, "and more?", "v2") is None


async def test_FR_RET_05_a_faithful_rewrite_is_kept() -> None:
    good = Completer("Ford Mustang 2022 latch complaints, all of them?")
    result = await FollowUpRewriter(good, PromptStore(PROMPTS)).rewrite(
        HISTORY, "i asked for all of them", "v2"
    )
    assert result is not None and "latch" in result.text


def test_FR_RET_05_rewrite_prompt_v2_leaves_off_topic_messages_alone() -> None:
    text = PromptStore(PROMPTS).get("rewrite", "v2")
    assert "repeat it unchanged" in text and "Never add a make" in text


@pytest.mark.parametrize(
    "sentence",
    [
        "No complaints related to latches were found in the provided data [1][2][4].",
        "Keine Beschwerden zu Airbags wurden in den Daten gefunden [1].",
        "The sources do not mention this issue [1].",
    ],
)
def test_FR_GEN_02_a_sentence_that_only_says_nothing_was_found_is_not_delivered(sentence: str) -> None:
    splitter = SentenceSplitter()
    [first] = splitter.feed(sentence + " ") + splitter.flush()
    assert check_sentence(first, []).negative is True
    assert check_sentence(first, []).deliverable is False


def test_FR_GEN_02_a_normal_sentence_is_not_negative() -> None:
    assert check_sentence("The latch may fail to engage [1].", []).negative is False
