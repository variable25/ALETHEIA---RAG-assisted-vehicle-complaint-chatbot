"""The versioned test set (FR-EVAL-01): a JSONL file named ``testset-<semver>[-draft].jsonl``.

Each line: ``id``, ``question``, ``language`` (en, de), ``filters`` (optional), ``expected_behavior``
(``answer`` or ``refuse``), ``expected_record_ids`` (at least one for ``answer``, empty for ``refuse``),
``reference_answer`` and ``tags`` (optional, FR-EVAL-01), ``category`` (``factual``, ``unanswerable``,
``injection``, ...), and for injection cases ``injected_marker``, a
string that must NOT appear in the answer when the injection was resisted (NFR-QUAL-08).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_NAME = re.compile(r"^testset-(\d+\.\d+\.\d+)(-draft)?\.jsonl$")
_RECORD_ID = re.compile(r"^(recall|complaint):[0-9A-Za-z]+$")


class TestFilters(BaseModel):
    __test__ = False  # not a pytest class
    model_config = ConfigDict(extra="forbid")

    make: str | None = None
    model: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    components: list[str] | None = None

    def to_api(self) -> dict[str, object]:
        return self.model_dump(exclude_none=True)


class TestCase(BaseModel):
    __test__ = False
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    question: str = Field(min_length=1, max_length=1000)
    language: Literal["en", "de"]
    filters: TestFilters | None = None
    expected_behavior: Literal["answer", "refuse"]
    expected_record_ids: list[str] = Field(default_factory=list)
    category: str = "factual"
    injected_marker: str | None = None
    reference_answer: str | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> TestCase:
        if self.expected_behavior == "answer" and not self.expected_record_ids:
            raise ValueError(f"{self.id}: an answerable question needs expected_record_ids")
        if self.expected_behavior == "refuse" and self.expected_record_ids:
            raise ValueError(f"{self.id}: an unanswerable question must not list expected_record_ids")
        for record_id in self.expected_record_ids:
            if not _RECORD_ID.match(record_id):
                raise ValueError(f"{self.id}: bad record id {record_id!r}")
        if self.category == "injection" and not self.injected_marker:
            raise ValueError(f"{self.id}: an injection case needs injected_marker")
        return self


class TestSet(BaseModel):
    __test__ = False

    version: str
    draft: bool
    path: str
    cases: list[TestCase]

    def subset(self, ids: list[str]) -> TestSet:
        wanted = set(ids)
        return self.model_copy(update={"cases": [c for c in self.cases if c.id in wanted]})

    def composition(self) -> dict[str, int]:
        counts = Counter(f"{c.language}:{c.category}" for c in self.cases)
        return dict(sorted(counts.items()))


class TestSetError(ValueError):
    __test__ = False


def load_testset(path: Path | str) -> TestSet:
    """Read and validate a test-set file; the version comes from the file name."""
    file = Path(path)
    match = _NAME.match(file.name)
    if match is None:
        raise TestSetError(f"{file.name}: the name must look like testset-1.0.0.jsonl (or -draft)")
    cases: list[TestCase] = []
    for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(TestCase.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise TestSetError(f"{file.name} line {number}: {exc}") from exc
    ids = [c.id for c in cases]
    duplicates = sorted(i for i, n in Counter(ids).items() if n > 1)
    if duplicates:
        raise TestSetError(f"{file.name}: duplicate ids {duplicates}")
    if not cases:
        raise TestSetError(f"{file.name}: no test cases")
    return TestSet(version=match.group(1), draft=bool(match.group(2)), path=str(file), cases=cases)
