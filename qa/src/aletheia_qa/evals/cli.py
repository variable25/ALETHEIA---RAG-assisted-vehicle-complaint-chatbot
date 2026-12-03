"""``aletheia-eval``: run a test set against a running API.

aletheia-eval --testset qa/testsets/testset-1.0.0-draft.jsonl --base-url http://localhost:8000
aletheia-eval --testset ... --ids Q001 Q002 --smoke          # CI smoke evaluation (FR-EVAL-08)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from aletheia_qa.evals.judged import judge_results, ollama_complete, records_from_api, unknown_with_full_text
from aletheia_qa.evals.runner import (
    DEFAULT_PARALLEL,
    check_targets,
    estimate_cost,
    now,
    run_testset,
    smoke_gate,
    store_run,
    summarise,
)
from aletheia_qa.evals.testset import load_testset


def rejudge(args: argparse.Namespace) -> int:
    """Judge the stored answers of a run again (the run file itself stays read-only and unchanged)."""
    import os

    from aletheia_qa.evals.runner import QuestionResult

    document = json.loads(args.rejudge.read_text(encoding="utf-8"))
    names = QuestionResult.__dataclass_fields__
    results = [QuestionResult(**{k: v for k, v in row.items() if k in names}) for row in document["results"]]
    model = args.judge_model or os.environ.get("OLLAMA_CHAT_MODEL", "qwen2.5:7b-instruct")
    url = args.ollama_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    fetch = records_from_api(args.base_url)
    judged = judge_results(ollama_complete(url, model), results, fetch)
    judged["unknown_identifiers"] = unknown_with_full_text(results, fetch)
    out = args.rejudge.with_suffix(".judge.json")
    out.write_text(json.dumps({"judge": judged, "model": model}, indent=2), encoding="utf-8")
    print(json.dumps(judged, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an Aletheia evaluation.")
    parser.add_argument("--rejudge", type=Path, help="score the answers of a stored run again, no API needed")
    parser.add_argument("--testset", type=Path, required=False)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--parallel", type=int, default=DEFAULT_PARALLEL)
    parser.add_argument("--ids", nargs="*", help="run only these question IDs")
    parser.add_argument("--smoke", action="store_true", help="apply the CI smoke gate and exit 1 on failure")
    parser.add_argument("--out", type=Path, default=Path("qa/runs"))
    parser.add_argument(
        "--config-name", default="default", help="pipeline config the API is running (recorded)"
    )
    parser.add_argument(
        "--meta",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra run facts to store (config_id, config_version, models, prompt_versions ...), repeatable",
    )
    parser.add_argument("--judge", choices=["none", "ollama"], default="none", help="judge-based metrics")
    parser.add_argument(
        "--judge-model", default=None, help="Ollama model for the judge (default OLLAMA_CHAT_MODEL)"
    )
    parser.add_argument("--ollama-url", default=None)
    args = parser.parse_args(argv)
    meta = dict(item.split("=", 1) for item in args.meta if "=" in item)

    if args.rejudge:
        return rejudge(args)
    if args.testset is None:
        parser.error("--testset is required")
    testset = load_testset(args.testset)
    if args.ids:
        testset = testset.subset(args.ids)
    print(
        f"{len(testset.cases)} questions, estimated cost EUR {estimate_cost(len(testset.cases)):.2f}",
        file=sys.stderr,
    )
    started, clock = now(), time.monotonic()
    results = asyncio.run(run_testset(testset, args.base_url, parallel=args.parallel))
    duration = time.monotonic() - clock
    judged = None
    if args.judge == "ollama":
        import os

        model = args.judge_model or os.environ.get("OLLAMA_CHAT_MODEL", "qwen2.5:7b-instruct")
        url = args.ollama_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        fetch = records_from_api(args.base_url)
        judged = judge_results(ollama_complete(url, model), results, fetch)
        judged["unknown_identifiers"] = unknown_with_full_text(results, fetch)
    path = store_run(
        args.out,
        testset,
        results,
        judged=judged,
        config={"name": args.config_name, "base_url": args.base_url, **meta},
        started=started,
        duration_seconds=duration,
    )
    summary = summarise(testset, results)
    if judged:
        judged = {k: v for k, v in judged.items() if k != "unknown_identifiers"}
        summary["judge"] = judged
    print(json.dumps({"run": str(path), "summary": summary, "targets": check_targets(summary)}, indent=2))
    if args.smoke:
        ok, problems = smoke_gate(summary, results)
        for problem in problems:
            print(f"smoke gate: {problem}", file=sys.stderr)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
