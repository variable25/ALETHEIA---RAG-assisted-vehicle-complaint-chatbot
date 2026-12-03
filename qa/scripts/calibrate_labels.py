"""QA-08: compare the developer's hand labels (xlsx: faithful / citations_support) with the local judge.

    uv run --package aletheia-qa --with openpyxl python qa/scripts/calibrate_labels.py \
        --labels qa/reports/calibration-20-v3.xlsx --run qa/runs/<run>.json \
        --bodies qa/runs/bodies.json --out qa/reports/calibration-result.json

``--bodies`` is a JSON object {record_id: full body_text} read from the database (read-only). Only rows whose
answer was an answer (not a refusal) are compared. Judge verdict = every claim or citation supported.
"""

import argparse
import json
import os
from pathlib import Path

from aletheia_qa.evals.judged import MistralJudge, ollama_complete
from aletheia_qa.judge.judge import calibrate, citation_precision, faithfulness


def _repair(text: str) -> str:
    """Older run files hold UTF-8 text decoded as cp1252 (fixed in the runner on 2026-12-03)."""
    for encoding in ("cp1252", "latin-1"):
        try:
            return text.encode(encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


def main() -> int:
    from openpyxl import load_workbook  # pyright: ignore[reportMissingModuleSource]

    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--bodies", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge", choices=["ollama", "mistral"], default="ollama")
    parser.add_argument("--mistral-model", default="mistral-small-latest")
    parser.add_argument("--ledger", type=Path, default=Path("qa/runs/mistral-spend.json"))
    args = parser.parse_args()

    sheet = load_workbook(args.labels).active
    assert sheet is not None
    rows = list(sheet.iter_rows(min_row=2, values_only=True))
    run = {r["id"]: r for r in json.loads(args.run.read_text(encoding="utf-8"))["results"]}
    bodies: dict[str, str] = json.loads(args.bodies.read_text(encoding="utf-8"))
    if args.judge == "mistral":
        model = args.mistral_model
        complete = MistralJudge(os.environ["MISTRAL_API_KEY"], model, args.ledger)
    else:
        model = os.environ.get("OLLAMA_CHAT_MODEL", "qwen2.5:7b-instruct")
        complete = ollama_complete(os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"), model)

    per_row: dict[str, dict] = {}
    labels = {"faithful": {}, "citations": {}}
    verdicts = {"faithful": {}, "citations": {}}
    for row in rows:
        qid, answer_type, faithful, citations = str(row[1]), row[3], row[7], row[8]
        if answer_type != "answer":
            continue
        result = run[qid]
        answer = _repair(result["answer"])
        sources = {
            int(n): bodies.get(text.split(" ", 1)[0], _repair(text))
            for n, text in result["source_by_n"].items()
        }
        f = faithfulness(complete, answer, list(sources.values()))
        p = citation_precision(complete, answer, sources)
        per_row[qid] = {"hand": [faithful, citations], "judge_faithfulness": f, "judge_citation_precision": p}
        for key, hand, score in (("faithful", faithful, f), ("citations", citations, p)):
            hand_value = str(hand or "").strip().upper()
            if hand_value in ("Y", "N"):
                labels[key][qid] = hand_value == "Y"
                verdicts[key][qid] = None if score is None else score >= 1.0
    summary = {}
    for key in labels:
        result = calibrate(labels[key], verdicts[key])
        summary[key] = {
            "rows": result.items,
            "agreed": result.agreed,
            "agreement": result.agreement,
            "accepted_at_80_percent": result.accepted,
            "disagreements": result.disagreements,
        }
    if isinstance(complete, MistralJudge):
        print(
            f"Mistral: {complete.calls} calls tokens {complete.input_tokens} in, {complete.output_tokens} out, "
            f"ledger EUR {complete.spent():.4f}"
        )
    document = {"judge_model": model, "run": args.run.name, "summary": summary, "rows": per_row}
    args.out.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
