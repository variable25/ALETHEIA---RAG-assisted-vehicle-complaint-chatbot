"""Is a message about vehicles, recalls or complaints at all? (FR-GEN-04, FR-RET-05)

The follow-up rewriter turns "and for 2022?" into a full question from the conversation history. Used on a
message that has nothing to do with vehicles ("are u interested in football?") it produced an in-domain
question and a cited answer. So the raw message is classified **before any rewrite**, by rules (no model,
no cost, same result every time):

* a message with a domain word (recall, complaint, a component, a make from the database, a number, ...) is
  in scope;
* with a conversation behind it, a message that points back ("it", "and", "what about", "why", "more", ...)
  or is only one or two words is a follow-up and is left to the rewriter;
* anything else is **off-topic**: no rewrite, no retrieval, no model call, the refusal template.

``introduces_new_terms`` is the second guard: a rewrite that adds a year, make or component that is neither
in the message nor in the conversation is thrown away and the message is used as typed.

Pure functions, tested without a model or a database.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from aletheia_api.retrieval.vehicle import VehicleCatalog

# Word stems (prefix match) that say the message is about vehicles, recalls or complaints. English and German.
_DOMAIN_STEMS = (
    "recall rückruf rueckruf rückruf complain beschwerd defect defekt mangel mängel safety sicherheit "
    "vehicle fahrzeug truck lkw pkw auto wagen suv pickup nhtsa odi campaign kampagne modelljahr baujahr "
    "brake bremse airbag engine motor steering lenkung tire tyre reifen wheel felge seat sitz belt gurt "
    "fuel kraftstoff tank electric elektr batter akku hybrid transmission getriebe suspension fahrwerk "
    "door tür tuer lock schloss latch light licht scheinwerfer wiper wischer windshield windschutz "
    "camera kamera visib sicht fire brand stall accelerat beschleunig cruise software structur body "
    "karosserie remedy abhilfe dealer händler haendler stabil powertrain antrieb exhaust abgas "
    "leak undicht crash unfall injur verletz warranty garantie "
    "data daten record datensatz sources quelle dataset"
).split()
_DOMAIN = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in _DOMAIN_STEMS) + r")", re.IGNORECASE)
_DIGIT = re.compile(r"\d")

# Words that refer back to the conversation: with history, such a message is a follow-up.
_FOLLOW_UP = re.compile(
    r"\b(?:it|its|that|this|those|these|them|they|there|one|ones|also|too|same|other|another|more|again|"
    r"instead|previous|before|above|earlier|asked|said|mentioned|meant|mean|only|just|why|how\s+many|"
    r"what\s+about|how\s+about|"
    r"which|"
    r"es|dies\w*|davon|dazu|dafür|dabei|auch|noch|mehr|wieder|stattdessen|vorher|oben|gefragt|gesagt|"
    r"warum|wieso|weshalb|wie\s+viele|was\s+ist\s+mit|wie\s+sieht|welche\w*)\b"
    r"|^\s*(?:and|or|but|und|oder|aber|dann|then)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[\wäöüß'-]+")
SHORT_FOLLOW_UP_WORDS = 2  # with history, one or two words ("Really?", "Details?") are left to the rewriter

# Component words a rewrite must not invent (they are in the NHTSA component taxonomy).
_COMPONENT_STEMS = (
    "brake bremse airbag engine motor steering lenkung tire tyre reifen wheel seat belt gurt fuel kraftstoff "
    "electric elektr battery batterie hybrid transmission getriebe suspension fahrwerk lock latch schloss "
    "light licht wiper windshield camera kamera visib sicht stability stabilit structure body karosserie "
    "powertrain exhaust abgas cruise assist assistenz"
).split()
_COMPONENT = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in _COMPONENT_STEMS) + r")\w*", re.IGNORECASE)
_YEAR = re.compile(r"(?<![\dA-Za-z])(20(?:19|2[0-5]))(?![\dA-Za-z])")


def is_off_topic(message: str, has_history: bool, catalog: VehicleCatalog | None = None) -> bool:
    """True when the message has nothing to do with vehicles and does not refer back to a conversation."""
    text = " ".join(message.split())
    if not text or _DIGIT.search(text) or _DOMAIN.search(text):
        return False
    if catalog is not None and (catalog.find_make(text) is not None or catalog.find_model(text) is not None):
        return False
    if has_history and (_FOLLOW_UP.search(text) or len(_WORD.findall(text)) <= SHORT_FOLLOW_UP_WORDS):
        return False
    return True


def _components(text: str) -> set[str]:
    return {m.group(0).lower()[:5] for m in _COMPONENT.finditer(text)}


def introduces_new_terms(
    rewrite: str,
    message: str,
    history_text: str,
    catalog: Callable[[], VehicleCatalog] | VehicleCatalog | None = None,
) -> bool:
    """True when the rewrite names a year, make or component found in neither message nor history."""
    known = f"{message}\n{history_text}"
    if set(_YEAR.findall(rewrite)) - set(_YEAR.findall(known)):
        return True
    if _components(rewrite) - _components(known):
        return True
    if catalog is not None:
        vehicles = catalog() if callable(catalog) else catalog
        # Every make of the conversation counts, not only the longest name: an answer that mentions
        # "Mercedes-Maybach" must not block a rewrite that says "Mercedes-Benz" (manual test, Dec 2026).
        if vehicles.find_makes(rewrite) - vehicles.find_makes(known):
            return True
    return False
