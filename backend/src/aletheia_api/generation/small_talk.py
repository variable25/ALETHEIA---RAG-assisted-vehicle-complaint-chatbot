"""Fixed small-talk replies (FR-GEN-09, D-15), English and German.

Plain text, no model, no sources, no citations. Greeting and help replies explain what Aletheia covers
and offer example questions; thanks and goodbye are short. The examples match the data scope (D-08:
passenger cars and light trucks, model years 2019 to 2025).
"""

from __future__ import annotations

from aletheia_api.generation.router import Language, SmallTalkCategory

_SCOPE_EN = (
    "I'm Aletheia. I answer questions about vehicle recalls and owner complaints from public NHTSA data "
    "(passenger cars and light trucks, model years 2019 to 2025), and every statement comes with its source."
)
_SCOPE_DE = (
    "Ich bin Aletheia. Ich beantworte Fragen zu Fahrzeugrückrufen und Kundenbeschwerden aus den "
    "öffentlichen NHTSA-Daten (Pkw und leichte Lkw, Modelljahre 2019 bis 2025), und jede Aussage "
    "wird mit ihrer Quelle belegt."
)

TEMPLATES: dict[Language, dict[SmallTalkCategory, str]] = {
    "en": {
        "greeting": (
            f"Hello! {_SCOPE_EN} You could ask:\n"
            "- Are there brake recalls for the 2021 Ford F-150?\n"
            "- What do owners complain about with the Tesla Model 3 steering?"
        ),
        "help": (
            f"{_SCOPE_EN} You can narrow a question with the filters for make, model, year and component. "
            "For example:\n"
            "- Which recalls affect airbags in 2022 Toyota Camry models?\n"
            "- What did owners report about engine stalling in the 2020 Honda Civic?\n"
            "If the data does not cover a question, I will say so instead of guessing."
        ),
        "thanks": "You're welcome! Ask me another question about recalls or complaints whenever you like.",
        "goodbye": "Goodbye! Come back any time with a question about recalls or complaints.",
    },
    "de": {
        "greeting": (
            f"Hallo! {_SCOPE_DE} Zum Beispiel können Sie fragen:\n"
            "- Gibt es Bremsen-Rückrufe für den Ford F-150 Baujahr 2021?\n"
            "- Worüber beschweren sich Halter beim Tesla Model 3 im Bereich Lenkung?"
        ),
        "help": (
            f"{_SCOPE_DE} Mit den Filtern für Marke, Modell, Jahr und Komponente können Sie die Frage "
            "eingrenzen. Zum Beispiel:\n"
            "- Welche Rückrufe betreffen Airbags beim Toyota Camry 2022?\n"
            "- Was berichten Halter über Motorstottern beim Honda Civic 2020?\n"
            "Wenn die Daten eine Frage nicht abdecken, sage ich das, statt zu raten."
        ),
        "thanks": (
            "Gern geschehen! Stellen Sie mir jederzeit eine weitere Frage zu Rückrufen oder Beschwerden."
        ),
        "goodbye": (
            "Auf Wiedersehen! Kommen Sie jederzeit mit einer Frage zu Rückrufen oder Beschwerden wieder."
        ),
    },
}


def small_talk_reply(category: SmallTalkCategory, language: Language) -> str:
    return TEMPLATES[language][category]
