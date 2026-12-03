"""Score a stored run with the judge (faithfulness, citation precision, relevance) on repaired text.

    uv run --package aletheia-qa python qa/scripts/judge_run.py --run qa/runs/<run>.json \
        --bodies qa/runs/run_bodies.json --out qa/reports/judge-<run>.json --judge mistral

``--bodies`` maps record id to full body text (read-only database export). Old run files hold mojibake,
repaired here. Mistral spend is capped by the ledger (EUR 1 in total).
"""

import argparse
import json
import os
from pathlib import Path

from aletheia_qa.evals.judged import MistralJudge, judge_results, ollama_complete
from aletheia_qa.evals.runner import QuestionResult


def _repair(text: str) -> str:
    for encoding in ("cp1252", "latin-1"):
        try:
            return text.encode(encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--bodies", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge", choices=["ollama", "mistral"], default="mistral")
    parser.add_argument("--mistral-model", default="mistral-small-latest")
    parser.add_argument("--ledger", type=Path, default=Path("qa/runs/mistral-spend.json"))
    args = parser.parse_args()

    bodies: dict[str, str] = json.loads(args.bodies.read_text(encoding="utf-8"))
    names = QuestionResult.__dataclass_fields__
    document = json.loads(args.run.read_text(encoding="utf-8"))
    results = []
    for row in document["results"]:
        result = QuestionResult(**{k: v for k, v in row.items() if k in names})
        result.answer = _repair(result.answer)
        result.source_by_n = {n: _repair(t) for n, t in result.source_by_n.items()}
        results.append(result)
    if args.judge == "mistral":
        complete = MistralJudge(os.environ["MISTRAL_API_KEY"], args.mistral_model, args.ledger)
        model = args.mistral_model
    else:
        model = os.environ.get("OLLAMA_CHAT_MODEL", "qwen2.5:7b-instruct")
        complete = ollama_complete(os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"), model)
    judged = judge_results(complete, results, record_text=lambda rid: bodies.get(rid, ""))
    per_question = {r.id: r.judge_scores for r in results if r.judge_scores}
    args.out.write_text(
        json.dumps(
            {"judge_model": model, "run": args.run.name, "summary": judged, "per_question": per_question},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(judged, indent=2))
    if isinstance(complete, MistralJudge):
        print(f"Mistral: {complete.calls} calls, ledger EUR {complete.spent():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
