"""Query router: small talk or question (FR-GEN-09, D-15).

Small talk means greetings, introductions, thanks, goodbyes, "how are you" and "what can you do?".
It is answered from fixed templates (``small_talk.py``) with **no retrieval and no LLM call**.

The classifier is a rule set, not a model, so it costs nothing and behaves the same every time. A message
is small talk only when, after the known small-talk phrases are taken out, (almost) nothing is left. So
"Hi, my name is Lena" is small talk and "Hi, any brake recalls for the 2021 F-150?" is a question.
**When unsure it says question** (FR-GEN-09): a question wrongly answered with a template is worse than
one wasted search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

SmallTalkCategory = Literal["greeting", "help", "thanks", "goodbye"]
Language = Literal["en", "de"]

MAX_LENGTH = 80  # a longer message is a question
MAX_LEFTOVER_WORDS = 1  # what may remain after the phrases are removed, e.g. a name: "Hi Lena"

# A name after "I am" / "ich bin" must be capitalised, so "I am worried about airbags" is no introduction.
_CAP_NAME = r"[A-ZÄÖÜ][\w'-]*(?:\s+[A-ZÄÖÜ][\w'-]*)?"
_ANY_NAME = r"\w[\w'-]*(?:\s+\w[\w'-]*)?"

# (category, language the phrase shows or None, pattern); matched case-insensitively except capitalised names.
_RULES: list[tuple[SmallTalkCategory, Language | None, str]] = [
    ("greeting", None, r"\b(?:hi|hey|hello|yo)\b"),
    ("greeting", "en", r"\b(?:greetings|howdy|good\s+(?:morning|afternoon|evening|day))\b"),
    (
        "greeting",
        "de",
        r"\b(?:hallo|hallöchen|servus|moin|grüezi|guten\s+(?:morgen|tag|abend)|grüß\s+(?:dich|gott))\b",
    ),
    ("greeting", "en", rf"\bmy\s+name\s+is\s+{_ANY_NAME}|\b(?:i\s+am|i'm|this\s+is)\s+(?-i:{_CAP_NAME})"),
    (
        "greeting",
        "de",
        rf"\b(?:mein\s+name\s+ist|ich\s+heiße|ich\s+heisse)\s+{_ANY_NAME}|\bich\s+bin\s+(?-i:{_CAP_NAME})",
    ),
    (
        "greeting",
        "en",
        r"\bnice\s+to\s+meet\s+you\b|\bhow\s+are\s+you(?:\s+(?:doing|today))?\b|\bhow'?s\s+it\s+going\b",
    ),
    ("greeting", "de", r"\bfreut\s+mich\b|\bwie\s+geht(?:'?s|\s+es)(?:\s+(?:dir|ihnen|euch))?\b"),
    (
        "help",
        "en",
        r"\b(?:what\s+(?:can|do)\s+you\s+(?:do|help\s+(?:me\s+)?with)|who\s+are\s+you|what\s+are\s+you"
        r"|what\s+is\s+aletheia|how\s+(?:does\s+this\s+work|can\s+you\s+help(?:\s+me)?)|help(?:\s+me)?)\b",
    ),
    (
        "help",
        "de",
        r"\b(?:was\s+(?:kannst|können|könnt)\s+(?:du|sie|ihr)(?:\s+alles)?|wer\s+bist\s+du|wer\s+sind\s+sie"
        r"|was\s+bist\s+du|was\s+ist\s+aletheia|wie\s+funktioniert\s+(?:das|es)"
        r"|wie\s+kannst\s+du\s+(?:mir\s+)?helfen|hilfe)\b",
    ),
    (
        "thanks",
        "en",
        r"\b(?:thanks|thank\s+you|thx|cheers|many\s+thanks|much\s+appreciated|very\s+much|so\s+much)\b",
    ),
    ("thanks", "de", r"\b(?:danke(?:\s+(?:schön|sehr))?|dankeschön|vielen\s+dank|besten\s+dank)\b"),
    ("goodbye", "en", r"\b(?:bye|goodbye|see\s+you(?:\s+(?:later|soon))?|good\s+night|take\s+care)\b"),
    (
        "goodbye",
        "de",
        r"\b(?:tschüss|tschüs|tschau|ciao|auf\s+wiedersehen|bis\s+(?:bald|später)|gute\s+nacht)\b",
    ),
]
_COMPILED: list[tuple[SmallTalkCategory, Language | None, re.Pattern[str]]] = [
    (cat, lang, re.compile(pat, re.IGNORECASE)) for cat, lang, pat in _RULES
]

# Words that never count as a leftover name: they mean the person asks about the data.
_DOMAIN_WORDS = frozenset(
    "recall recalls rückruf rückrufe complaint complaints beschwerde beschwerden defect defects defekt "
    "brake brakes bremse bremsen airbag airbags engine motor steering lenkung fire brand crash unfall "
    "ford tesla bmw vw toyota honda".split()
)
_WORD = re.compile(r"[\wäöüß'-]{2,}")

# Priority when several phrases match: "Hi, what can you do?" gets the help reply.
_PRIORITY: tuple[SmallTalkCategory, ...] = ("help", "goodbye", "thanks", "greeting")


@dataclass(frozen=True, slots=True)
class Route:
    kind: Literal["small_talk", "question", "off_topic"]
    category: SmallTalkCategory | None = None
    language: Language | None = None  # set only when the words show it ("hallo", "was kannst du")


QUESTION = Route("question")
OFF_TOPIC = Route("off_topic")  # set by the service (topic.is_off_topic), never by ``classify``


def classify(message: str) -> Route:
    """Small talk (with category and language) or a question. Unsure means question."""
    text = " ".join(message.replace(chr(0x2019), "'").split())  # typographic apostrophe
    if not text or len(text) > MAX_LENGTH or any(ch.isdigit() for ch in text):
        return QUESTION

    found: set[SmallTalkCategory] = set()
    languages: set[Language] = set()
    rest = text
    for category, language, pattern in _COMPILED:
        if pattern.search(rest):
            found.add(category)
            if language is not None:
                languages.add(language)
            rest = pattern.sub(" ", rest)
    if not found:
        return QUESTION

    leftover = _WORD.findall(rest)
    if len(leftover) > MAX_LEFTOVER_WORDS or any(w.lower() in _DOMAIN_WORDS for w in leftover):
        return QUESTION

    shown = next(iter(languages)) if len(languages) == 1 else None
    for chosen in _PRIORITY:
        if chosen in found:
            return Route("small_talk", chosen, shown)
    return QUESTION  # unreachable: found is not empty
