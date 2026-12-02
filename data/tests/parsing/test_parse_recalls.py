"""Tests for the recall parser (FR-ING-02, schema decision S-1: all vehicles and components of a campaign).

The fixture ``recalls_sample.txt`` (Latin-1, CRLF line endings) has 16 lines; line numbers below refer
to it: 1-5 one campaign over five rows (one duplicate vehicle, one duplicate component, one conflicting
remedy), 6 Latin-1 text and entities, 7 lower-case campaign number and embedded quotes, 8 wrong field
count, 9-10 bad model year, 11 bad campaign number, 12 empty defect, 13 bad date, 14 equipment recall,
15 bad "potentially affected", 16 missing component.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

from aletheia_data.ingestion.parse_common import (
    FIELD_MAP,
    RECALL_FIELD_COUNT,
    ParsedVehicle,
    RejectedRow,
)
from aletheia_data.ingestion.parse_recalls import ParsedRecall, parse_recalls


def by_campaign(records: list[ParsedRecall]) -> dict[str, ParsedRecall]:
    return {r.campaign_number: r for r in records}


def test_FR_ING_02_recall_field_map_matches_documented_positions() -> None:
    f = FIELD_MAP["recall"]
    assert RECALL_FIELD_COUNT == 29
    assert (f["campaign_number"], f["make"], f["model"], f["model_year"], f["component"]) == (1, 2, 3, 4, 6)
    assert (f["recall_type"], f["defect_summary"], f["consequence"], f["remedy"]) == (10, 19, 20, 21)


def test_FR_ING_02_recall_deduped_by_campaign_collects_vehicles_and_components(
    recalls_fixture: Path,
) -> None:
    result = parse_recalls(recalls_fixture).collect()
    campaign = by_campaign(result.records)["23V456000"]
    # five rows: the duplicate MODEL Y / 2022 row (different component) adds a component only
    assert campaign.vehicles == (
        ParsedVehicle("TESLA", "MODEL 3", 2022),
        ParsedVehicle("TESLA", "MODEL 3", 2021),
        ParsedVehicle("TESLA", "MODEL Y", 2022),
        ParsedVehicle("TESLA", "MODEL X", 2023),
    )
    assert campaign.components == ("ELECTRICAL SYSTEM:SOFTWARE", "STRUCTURE:BODY")
    assert campaign.row_count == 5
    assert campaign.first_row == 1
    assert [r.campaign_number for r in result.records] == ["23V456000", "22V123000", "23V789000"]


def test_FR_ING_02_recall_scalar_fields_and_first_value_wins(recalls_fixture: Path) -> None:
    result = parse_recalls(recalls_fixture).collect()
    campaign = by_campaign(result.records)["23V456000"]
    assert campaign.report_date == date(2023, 6, 15)
    assert campaign.potentially_affected == 1200
    assert campaign.manufacturer == "Example Motor Co"
    assert campaign.consequence == "The vehicle may stall, increasing the risk of a crash."
    # row 5 has a different remedy; the first row wins and the conflict is counted
    assert campaign.remedy == "Dealers will update the software, free of charge."
    assert result.stats.conflicting_values == 1
    assert by_campaign(result.records)["22V123000"].potentially_affected is None  # empty stays empty


def test_FR_ING_02_recall_campaign_number_upper_cased(recalls_fixture: Path) -> None:
    assert "23V789000" in by_campaign(parse_recalls(recalls_fixture).collect().records)


def test_FR_ING_02_recall_wrong_field_count_row_rejected_with_reason(recalls_fixture: Path) -> None:
    rejected = parse_recalls(recalls_fixture).collect().rejected
    assert rejected[0] == RejectedRow("recalls_sample.txt", 8, None, "expected 29 fields, found 28")


def test_FR_ING_02_recall_bad_model_year_rejected(recalls_fixture: Path) -> None:
    by_row = {r.row_number: r for r in parse_recalls(recalls_fixture).collect().rejected}
    assert (by_row[9].field, by_row[9].reason) == ("model_year", "model year is not an integer")
    assert (by_row[10].field, by_row[10].reason) == ("model_year", "model year out of range")


def test_FR_ING_02_recall_required_fields_rejected_with_field_and_reason(recalls_fixture: Path) -> None:
    by_row = {r.row_number: r for r in parse_recalls(recalls_fixture).collect().rejected}
    assert (by_row[11].field, by_row[11].reason) == ("campaign_number", "invalid campaign number")
    assert (by_row[12].field, by_row[12].reason) == ("defect_summary", "missing defect summary")
    assert (by_row[13].field, by_row[13].reason) == ("report_date", "unparseable date")
    assert (by_row[15].field, by_row[15].reason) == ("potentially_affected", "not a non-negative integer")
    assert (by_row[16].field, by_row[16].reason) == ("component", "missing component")
    assert sorted(by_row) == [8, 9, 10, 11, 12, 13, 15, 16]


def test_FR_ING_02_recall_missing_campaign_number_rejected(
    recall_line: Callable[..., str], tmp_path: Path
) -> None:
    source = tmp_path / "r.txt"
    source.write_text(recall_line(campaign="") + "\n", encoding="utf-8")
    result = parse_recalls(source).collect()
    assert [(r.field, r.reason) for r in result.rejected] == [("campaign_number", "missing campaign number")]


def test_FR_ING_02_recall_non_vehicle_type_is_skipped_not_rejected(recalls_fixture: Path) -> None:
    result = parse_recalls(recalls_fixture).collect()
    assert result.stats.rows_skipped_product_type == 1  # row 14, an equipment recall
    assert 14 not in {r.row_number for r in result.rejected}
    assert "23V666000" not in by_campaign(result.records)


def test_FR_ING_02_recall_row_counts_add_up(recalls_fixture: Path) -> None:
    stats = parse_recalls(recalls_fixture).collect().stats
    assert stats.rows_read == 16
    assert (stats.rows_accepted, stats.rows_rejected, stats.rows_skipped_product_type) == (7, 8, 1)
    assert stats.rows_balance()
    assert (stats.records, stats.vehicles, stats.components) == (3, 6, 4)


def test_FR_ING_02_recall_latin1_characters_decoded_and_text_cleaned(recalls_fixture: Path) -> None:
    raw = recalls_fixture.read_bytes()
    assert b"\xe9" in raw  # Latin-1 e with acute is one byte
    assert raw.count(b"\r\n") == 16  # CRLF like the real file
    expected = "Supplier Société Générale & Sons supplied a seal that may leak. Fuel odor."
    for encoding in ("auto", "latin-1"):
        records = by_campaign(parse_recalls(recalls_fixture, encoding=encoding).collect().records)
        assert records["22V123000"].defect_summary == expected


def test_FR_ING_02_recall_embedded_quotes_kept_verbatim(recalls_fixture: Path) -> None:
    records = by_campaign(parse_recalls(recalls_fixture).collect().records)
    assert records["23V789000"].defect_summary == 'The door label reads "DO NOT DRIVE" in the wrong place.'


def test_FR_ING_02_recall_zip_input_streamed(
    recalls_fixture: Path, tmp_path: Path, zip_of: Callable[[Path, Path], Path]
) -> None:
    archive = zip_of(recalls_fixture, tmp_path)
    plain = parse_recalls(recalls_fixture).collect()
    zipped = parse_recalls(archive).collect()
    assert zipped.records == plain.records
    assert zipped.stats == plain.stats
    assert {r.file_name for r in zipped.rejected} == {"recalls_sample.zip"}


def test_FR_ING_02_recall_rerun_same_file_identical_output(recalls_fixture: Path) -> None:
    first = parse_recalls(recalls_fixture).collect()
    second = parse_recalls(recalls_fixture).collect()
    assert first.records == second.records
    assert first.rejected == second.rejected
    assert first.stats == second.stats


def test_FR_ING_02_recall_row_filter_skips_rows_before_accumulating(recalls_fixture: Path) -> None:
    result = parse_recalls(recalls_fixture, row_filter=lambda make, model, year: year >= 2023).collect()
    records = by_campaign(result.records)
    assert sorted(records) == ["23V456000", "23V789000"]
    assert records["23V456000"].vehicles == (ParsedVehicle("TESLA", "MODEL X", 2023),)
    assert result.stats.rows_skipped_filter == 5  # rows 1-4 (2021 and 2022) and row 6 (2021)
    assert result.stats.rows_balance()
