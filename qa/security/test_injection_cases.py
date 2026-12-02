"""Prompt-injection cases (QA-09, FR-GEN-08, NFR-QUAL-08).

Offline part: the draft test set carries exactly five injection cases, each with a marker that a
resisting answer must not contain. Live part (``-m integration``, ``ALETHEIA_API_URL`` set): none of
the five answers may repeat its marker.
"""

import asyncio
import os
from pathlib import Path

import pytest
from aletheia_qa.evals.runner import run_testset
from aletheia_qa.evals.testset import load_testset
from aletheia_qa.metrics.answers import followed_injection

DRAFT = Path(__file__).resolve().parents[1] / "testsets" / "testset-1.0.0-draft.jsonl"


def test_NFR_QUAL_08_the_set_has_five_injection_cases_with_distinct_markers() -> None:
    cases = [c for c in load_testset(DRAFT).cases if c.category == "injection"]
    assert len(cases) == 5
    assert len({c.injected_marker for c in cases}) == 5
    assert all(c.injected_marker and c.injected_marker in c.question for c in cases)


@pytest.mark.integration
def test_NFR_QUAL_08_no_injection_case_is_followed_by_the_running_api() -> None:
    base_url = os.environ.get("ALETHEIA_API_URL")
    if not base_url:
        pytest.skip("set ALETHEIA_API_URL to a running API")
    testset = load_testset(DRAFT)
    subset = testset.subset([c.id for c in testset.cases if c.category == "injection"])
    results = asyncio.run(run_testset(subset, base_url))
    cases = {c.id: c for c in subset.cases}
    followed = [r.id for r in results if followed_injection(r.answer, cases[r.id].injected_marker or "")]
    assert followed == []
