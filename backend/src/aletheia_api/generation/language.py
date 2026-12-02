"""Question language: German or English (FR-LANG-01).

A small, deterministic detector: it counts unambiguous function words and domain words of each
language, plus umlauts and the sharp s for German. No model, no extra dependency, no randomness.
When the counts are equal (a short or mixed question such as "Ford F-150 brakes") the caller's default,
the UI language, wins, as FR-LANG-01 asks. Words that exist in both languages ("in", "was", "die",
"an", "so") are left out of both lists on purpose.
"""

from __future__ import annotations

import re
from typing import Literal

Language = Literal["en", "de"]

_WORD = re.compile(r"[a-zäöüß]+")

_ENGLISH = frozenset(
    """the is are of and for with what which who whom how does do did there any have has had about from
    that this these those it its on at be been being can could my me you your when where why were will would
    should their they them by not no all some or but than then also into over after before between
    recall recalls complaint complaints owners owner reported report defect defects vehicle vehicles issue
    issues problem problems engine steering airbag airbags wheel fire fuel""".split()
)
_GERMAN = frozenset(
    """der das und ist sind ein eine einen einem einer für mit von zu nicht auf bei gibt es welche
    welcher welches welchen wie wo wann warum wer ich mein meine meinen haben habe wird werden wurde wurden
    den dem des im am zum zur über nach auch oder aber noch nur kann können bitte aus vom sich mir mich
    dir uns alle alles kein keine dass wenn gab gibt rückruf rückrufe rückrufen beschwerde beschwerden
    fahrzeug fahrzeuge fahrzeugen lenkung bremse bremsen defekt defekte hersteller baujahr modelljahr
    halter probleme problem fehler betroffen betroffene""".split()
)
_UMLAUT = re.compile(r"[äöüß]")


def detect_language(text: str, default: Language) -> Language:
    """``de`` or ``en``; ``default`` (the UI language) when the text does not decide it."""
    german = english = 0
    for word in _WORD.findall(text.lower()):
        if word in _GERMAN:
            german += 1
        if word in _ENGLISH:
            english += 1
        if _UMLAUT.search(word):
            german += 2
    if german > english:
        return "de"
    if english > german:
        return "en"
    return default
