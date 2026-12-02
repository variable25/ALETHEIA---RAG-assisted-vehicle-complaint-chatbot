"""Judge-based metrics over a finished run (FR-EVAL-04): faithfulness, citation precision, answer relevance.

The judge is any ``complete(prompt) -> str``. ``ollama_complete`` is the local one (Mistral is not approved);
a judge that is the same model as the generator is lenient towards its own wording, so the numbers are only
quoted after the calibration check (FR-EVAL-05).
"""

from __future__ import annotations

import json
from collections.abc import Callable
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
