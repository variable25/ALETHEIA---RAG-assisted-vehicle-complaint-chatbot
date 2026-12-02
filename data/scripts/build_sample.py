"""Build the sample seed files (DATA-11, NFR-MAIN-04) from the real NHTSA flat files.

Developer tool, run rarely and by hand; the result is committed in ``data/samples/``:

    uv run --package aletheia-data python data/scripts/build_sample.py \\
        --complaints C_2015-2019.txt C_2020-2024.txt C_2025-2026.txt --recalls FLAT_RCL_POST_2010.txt

* Makes: FORD, TESLA, VOLKSWAGEN (the two smaller makes complete, Ford fills the rest). Model years 2019-2025.
* Recalls: up to 500 campaigns (all of Tesla and Volkswagen, the rest Ford). Complaints: 2,000 (Ford 800,
  Tesla 600, Volkswagen 600).
* The pick is deterministic: records are ordered by the SHA-256 of their ID and the first ones are taken.
* Complaints whose narrative still holds an e-mail address or phone number (by the PII scrub of the pipeline)
  are left out, so no personal detail is committed. Recalls are kept as they are: their texts hold only the
  manufacturer's and NHTSA's public contact numbers (the pipeline removes those when it loads them).
* The rows are copied unchanged in the original NHTSA layout, so the normal parsers read them. Each output
  is a zip with a fixed timestamp, so a rerun on the same input gives the same bytes.

Selected rows only keep the three makes and the year range, which keeps the files small.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from aletheia_data.ingestion.parse_common import FIELD_MAP
from aletheia_data.ingestion.scrub import scrub_text_counting

MAKES = ("FORD", "TESLA", "VOLKSWAGEN")
YEAR_FROM, YEAR_TO = 2019, 2025
RECALL_QUOTA = {"TESLA": 10_000, "VOLKSWAGEN": 10_000, "FORD": 10_000}
RECALL_TOTAL = 500
COMPLAINT_QUOTA = {"FORD": 800, "TESLA": 600, "VOLKSWAGEN": 600}
ZIP_TIME = (2026, 12, 2, 0, 0, 0)

_C = FIELD_MAP["complaint"]
_R = FIELD_MAP["recall"]


def _rows(path: Path) -> Iterator[list[str]]:
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        for line in handle:
            yield line.rstrip("\r\n").split("\t")


def _score(identifier: str) -> str:
    return hashlib.sha256(identifier.encode()).hexdigest()


def _year(value: str) -> int | None:
    return int(value) if value.isdigit() else None


def _clean(*texts: str) -> bool:
    return all(scrub_text_counting(text)[1] == 0 for text in texts)


def _write_zip(path: Path, member: str, lines: list[str]) -> None:
    info = zipfile.ZipInfo(member, date_time=ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(info, "\n".join(lines) + "\n")


def build_recalls(source: Path, out: Path) -> int:
    candidates: dict[str, set[str]] = defaultdict(set)  # make -> campaign numbers
    for row in _rows(source):
        if len(row) <= _R["remedy"] or row[_R["recall_type"]] != "V":
            continue
        make, year = row[_R["make"]].upper(), _year(row[_R["model_year"]])
        if make not in MAKES or year is None or not YEAR_FROM <= year <= YEAR_TO:
            continue
        candidates[make].add(row[_R["campaign_number"]])
    chosen: set[str] = set()
    for make in ("TESLA", "VOLKSWAGEN", "FORD"):  # small makes first, Ford fills the rest
        pool = sorted(candidates[make] - chosen, key=_score)
        room = RECALL_TOTAL - len(chosen)
        chosen.update(pool[: min(room, RECALL_QUOTA[make])])
    lines = [
        "\t".join(row)
        for row in _rows(source)
        if len(row) > _R["remedy"]
        and row[_R["campaign_number"]] in chosen
        and row[_R["recall_type"]] == "V"
        and row[_R["make"]].upper() in MAKES
        and (_year(row[_R["model_year"]]) or 0) in range(YEAR_FROM, YEAR_TO + 1)
    ]
    _write_zip(out, "sample_recalls.txt", lines)
    return len(chosen)


def build_complaints(sources: list[Path], out: Path) -> int:
    candidates: dict[str, dict[str, bool]] = defaultdict(dict)  # make -> {odi: clean}
    for source in sources:
        for row in _rows(source):
            if len(row) <= _C["product_type"] or row[_C["product_type"]] != "V":
                continue
            make, year = row[_C["make"]].upper(), _year(row[_C["model_year"]])
            if make not in MAKES or year is None or not YEAR_FROM <= year <= YEAR_TO:
                continue
            odi = row[_C["odi_number"]]
            narrative = row[_C["narrative"]]
            ok = len(narrative.strip()) >= 40 and _clean(narrative)
            candidates[make][odi] = candidates[make].get(odi, True) and ok
    chosen: set[str] = set()
    for make, quota in COMPLAINT_QUOTA.items():
        pool = sorted((odi for odi, ok in candidates[make].items() if ok), key=_score)
        chosen.update(pool[:quota])
    lines: list[str] = []
    for source in sources:
        for row in _rows(source):
            if (
                len(row) > _C["product_type"]
                and row[_C["odi_number"]] in chosen
                and row[_C["product_type"]] == "V"
                and row[_C["make"]].upper() in MAKES
                and (_year(row[_C["model_year"]]) or 0) in range(YEAR_FROM, YEAR_TO + 1)
            ):
                lines.append("\t".join(row))
    _write_zip(out, "sample_complaints.txt", lines)
    return len(chosen)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--complaints", nargs="+", type=Path, required=True)
    parser.add_argument("--recalls", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "samples")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    recalls = build_recalls(args.recalls, args.out / "sample_recalls.zip")
    complaints = build_complaints(args.complaints, args.out / "sample_complaints.zip")
    print(f"recalls: {recalls} campaigns, complaints: {complaints} ODI numbers")


if __name__ == "__main__":
    main()
