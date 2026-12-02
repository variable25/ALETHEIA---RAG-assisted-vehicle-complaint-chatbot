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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an Aletheia evaluation.")
    parser.add_argument("--testset", type=Path, required=True)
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
    args = parser.parse_args(argv)
    meta = dict(item.split("=", 1) for item in args.meta if "=" in item)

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
    path = store_run(
        args.out,
        testset,
        results,
        config={"name": args.config_name, "base_url": args.base_url, **meta},
        started=started,
        duration_seconds=duration,
    )
    summary = summarise(testset, results)
    print(json.dumps({"run": str(path), "summary": summary, "targets": check_targets(summary)}, indent=2))
    if args.smoke:
        ok, problems = smoke_gate(summary, results)
        for problem in problems:
            print(f"smoke gate: {problem}", file=sys.stderr)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
