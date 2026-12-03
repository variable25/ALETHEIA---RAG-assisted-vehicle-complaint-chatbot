"""Judge-based metrics over a finished run (FR-EVAL-04): faithfulness, citation precision, answer relevance.

The judge is any ``complete(prompt) -> str``. ``ollama_complete`` is local; ``MistralJudge`` is the paid
EU one (approved by Abhishek 2026-12-03 for calibration, hard cap EUR 1, tracked in a ledger file);
a judge that is the same model as the generator is lenient towards its own wording, so the numbers are only
quoted after the calibration check (FR-EVAL-05).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from aletheia_qa.evals.runner import QuestionResult
from aletheia_qa.judge.judge import (
    Complete,
    _parse,  # pyright: ignore[reportPrivateUsage]
    citation_precision,
    faithfulness,
)

RELEVANCE_PROMPT = """You check whether an answer addresses a question.
Question: \"\"\"{question}\"\"\"
Answer: \"\"\"{answer}\"\"\"
Does the answer address what the question asks (even if it is short)? Reply with one JSON object:
{{"relevant": true or false}}"""


def ollama_complete(base_url: str, model: str, timeout: float = 120.0) -> Complete:
    """A judge backed by a local Ollama model: temperature 0, JSON output."""

    def complete(prompt: str) -> str:
        response = httpx.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0},
            },
            timeout=timeout,
        )
        response.raise_for_status()
        return str(response.json()["message"]["content"])

    return complete


# EUR per 1,000,000 tokens (input, output). Deliberately on the high side of the public list prices, so the
# spend cap triggers early rather than late. The real bill is on the Mistral console.
MISTRAL_PRICES_EUR_PER_M = {"mistral-small-latest": (0.2, 0.6), "mistral-medium-latest": (0.5, 2.5)}


class SpendCapError(RuntimeError):
    """The judge stopped because the total Mistral spend would pass the cap."""


class MistralJudge:
    """A judge backed by the Mistral API (EU), temperature 0, JSON output, with a hard spend cap.

    Every call adds its estimated cost to a ledger file, so the cap holds across runs and processes."""

    def __init__(
        self, api_key: str, model: str, ledger: Path, cap_eur: float = 1.0, timeout: float = 120.0
    ) -> None:
        self.api_key, self.model, self.ledger, self.cap_eur, self.timeout = (
            api_key,
            model,
            ledger,
            cap_eur,
            timeout,
        )
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def spent(self) -> float:
        try:
            return float(json.loads(self.ledger.read_text(encoding="utf-8")).get("eur", 0.0))
        except (OSError, ValueError):
            return 0.0

    def _add(self, eur: float) -> None:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.ledger.write_text(json.dumps({"eur": self.spent() + eur}), encoding="utf-8")

    def __call__(self, prompt: str) -> str:
        if self.spent() >= self.cap_eur:
            raise SpendCapError(f"Mistral spend cap of EUR {self.cap_eur:.2f} reached")
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        response = httpx.Response(500)
        for attempt in range(6):
            response = httpx.post(
                "https://api.mistral.ai/v1/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout,
            )
            if response.status_code == 429 and attempt < 5:
                time.sleep(2 * (attempt + 1))
                continue
            response.raise_for_status()
            break
        data = response.json()
        usage = data.get("usage", {})
        tokens_in, tokens_out = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        price_in, price_out = MISTRAL_PRICES_EUR_PER_M.get(self.model, (2.5, 7.5))
        self._add((tokens_in * price_in + tokens_out * price_out) / 1_000_000)
        self.calls += 1
        self.input_tokens += tokens_in
        self.output_tokens += tokens_out
        return str(data["choices"][0]["message"]["content"])


def relevance(complete: Complete, question: str, answer: str) -> bool | None:
    data = _parse(complete(RELEVANCE_PROMPT.format(question=question, answer=answer)))
    value = data.get("relevant") if data else None
    return value if isinstance(value, bool) else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def records_from_api(base_url: str) -> Callable[[str], str]:
    """Full record text (``body_text``) from ``GET /v1/records/{id}``, cached; the source card holds only a
    short excerpt, so judging against the card would call correct sentences unsupported."""
    cache: dict[str, str] = {}

    def fetch(record_id: str) -> str:
        if record_id not in cache:
            try:
                response = httpx.get(f"{base_url}/v1/records/{record_id}", timeout=30)
                cache[record_id] = str(response.json().get("body_text", "")) if response.is_success else ""
            except (httpx.HTTPError, ValueError):
                cache[record_id] = ""
        return cache[record_id]

    return fetch


def _record_id_of(card_text: str) -> str:
    """Source-card text starts with the record ID (see ``runner._card_text``)."""
    return card_text.split(" ", 1)[0]


def unknown_with_full_text(
    results: list[QuestionResult], record_text: Callable[[str], str]
) -> dict[str, list[str]]:
    """NFR-QUAL-05 against the full text of the cited records (the card excerpt is short, so an identifier
    quoted from later in the record would wrongly look unknown)."""
    from aletheia_qa.metrics.answers import unknown_identifiers

    found: dict[str, list[str]] = {}
    for r in results:
        if r.status != "ok" or r.answer_type != "answer":
            continue
        texts = [record_text(_record_id_of(t)) or t for t in r.source_by_n.values()]
        unknown = sorted(unknown_identifiers(r.answer, texts))
        if unknown:
            found[r.id] = unknown
    return found


def judge_results(
    complete: Complete, results: list[QuestionResult], record_text: Callable[[str], str] | None = None
) -> dict[str, Any]:
    """Judge every answered question; per-question scores are written onto ``judge_scores`` of the result.

    With ``record_text`` each cited record is judged against its full text instead of the card excerpt."""
    faith: list[float] = []
    precision: list[float] = []
    relevant: list[float] = []
    unclear = 0
    for r in results:
        if r.status != "ok" or r.answer_type != "answer":
            continue
        sources = {int(k): v for k, v in r.source_by_n.items() if k.isdigit()}
        texts = list(r.source_texts)
        if record_text is not None:
            full = {k: record_text(_record_id_of(v)) or v for k, v in sources.items()}
            sources = full
            texts = list(full.values()) or texts
        f = faithfulness(complete, r.answer, texts)
        p = citation_precision(complete, r.answer, sources)
        rel = relevance(complete, r.question, r.answer)
        scores = {"faithfulness": f, "citation_precision": p, "relevant": rel}
        r.judge_scores = scores
        unclear += sum(1 for v in scores.values() if v is None)
        if f is not None:
            faith.append(f)
        if p is not None:
            precision.append(p)
        if rel is not None:
            relevant.append(1.0 if rel else 0.0)
    return {
        "faithfulness": _mean(faith),
        "citation_precision": _mean(precision),
        "answer_relevance": _mean(relevant),
        "answers_judged": len(faith),
        "unclear_verdicts": unclear,
    }


def dump(scores: dict[str, Any]) -> str:
    return json.dumps(scores, indent=2)
