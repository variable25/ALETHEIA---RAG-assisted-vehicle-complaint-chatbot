"""Tests for the traceability script (QA-03, SRS 8.1)."""

from pathlib import Path

from aletheia_qa.traceability import covered_ids, gaps, requirements

SRS = """
#### FR-GEN-03 Citation validation
#### FR-ING-05 Idempotent upsert
#### FR-ING-10 Re-embed on model change ~~Should~~ **Won't this time**
#### FR-ING-11 Provenance
#### NFR-QUAL-01 Faithfulness
"""


def test_FR_EVAL_08_requirement_ids_are_read_from_the_srs_headings() -> None:
    assert set(requirements(SRS)) == {"FR-GEN-03", "FR-ING-05", "FR-ING-11", "NFR-QUAL-01"}


def test_FR_EVAL_08_tests_cover_a_requirement_by_name(tmp_path: Path) -> None:
    (tmp_path / "test_a.py").write_text(
        "def test_FR_GEN_03_unknown_campaign_removed():\n    pass\n\ndef test_NFR_QUAL_01_x():\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "x.test.ts").write_text("it('FR-ING-05 same file twice', () => {})", encoding="utf-8")
    assert covered_ids(tmp_path) == {"FR-GEN-03", "NFR-QUAL-01", "FR-ING-05"}
    assert gaps(SRS, tmp_path) == ["FR-ING-11"]
