"""Traceability (QA-03, SRS 8.1): which requirement IDs have no test?

A test covers a requirement when its function name starts with the ID with dashes turned into underscores,
for example ``test_FR_GEN_03_unknown_campaign_removed`` covers FR-GEN-03. The requirement list comes from the
SRS headings (``#### FR-ING-05 Title``).

    aletheia-trace --srs "docs/Software Requirements Specification.md" --tests .   # exit 1 when gaps exist
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_HEADING = re.compile(r"^####\s+((?:FR|NFR)-[A-Z]+-\d{2})\b(.*)$", re.MULTILINE)
_TEST = re.compile(r"def (test_((?:FR|NFR)_[A-Z]+_\d{2}))_?\w*\(")
_SKIP_DIRS = {".venv", "node_modules", ".git", "__pycache__", ".next"}


def requirements(srs_text: str) -> dict[str, str]:
    """``{id: title}``; requirements moved to 1.1 ("Won't this time") are excluded."""
    found: dict[str, str] = {}
    for match in _HEADING.finditer(srs_text):
        title = match.group(2).strip()
        if "Won't this time" in title:
            continue
        found[match.group(1)] = title
    return found


def covered_ids(root: Path) -> set[str]:
    """IDs named by test functions in Python files and by ``test('FR-…')``-style names in TypeScript tests."""
    covered: set[str] = set()
    for path in root.rglob("*"):
        if any(part in _SKIP_DIRS for part in path.parts) or not path.is_file():
            continue
        if path.suffix == ".py":
            text = path.read_text(encoding="utf-8", errors="replace")
            covered |= {m.group(2).replace("_", "-", 2) for m in _TEST.finditer(text)}
        elif path.suffix in {".ts", ".tsx"} and "test" in path.name:
            text = path.read_text(encoding="utf-8", errors="replace")
            covered |= set(re.findall(r"\b((?:FR|NFR)-[A-Z]+-\d{2})\b", text))
    return covered


def gaps(srs_text: str, root: Path) -> list[str]:
    """Requirement IDs with no test, sorted."""
    return sorted(set(requirements(srs_text)) - covered_ids(root))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List requirement IDs that have no test.")
    parser.add_argument("--srs", type=Path, required=True)
    parser.add_argument("--tests", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    srs = args.srs.read_text(encoding="utf-8")
    reqs = requirements(srs)
    missing = gaps(srs, args.tests)
    print(f"{len(reqs) - len(missing)} of {len(reqs)} requirements have a test")
    for requirement in missing:
        print(f"  no test: {requirement}  {reqs[requirement]}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
