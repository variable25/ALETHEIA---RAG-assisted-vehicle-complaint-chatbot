"""Tests for the complaint parser (FR-ING-02: parse and validate, one bad row never aborts the load).

The fixture ``complaints_sample.txt`` has 20 lines; the line numbers in the assertions refer to it:
1-4 one ODI number over four rows, 5 Latin-1 text, 6 embedded quotes, 7-8 wrong field count,
9-11 bad model year, 12 empty narrative, 13 tire (not a vehicle), 14 bad ODI number, 15 blank line,
16 bad date, 17-19 two vehicles on one complaint, 20 bad flag.
"""

# ruff: noqa: RUF001  (typographic characters are the point of these tests)

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

from aletheia_data.ingestion.parse_common import (
    COMPLAINT_FIELD_COUNT,
    FIELD_MAP,
    ParsedVehicle,
    RejectedRow,
)
from aletheia_data.ingestion.parse_complaints import ParsedComplaint, parse_complaints


def by_odi(records: list[ParsedComplaint]) -> dict[str, ParsedComplaint]:
    return {r.odi_number: r for r in records}


def test_FR_ING_02_field_map_matches_documented_positions() -> None:
    f = FIELD_MAP["complaint"]
    assert COMPLAINT_FIELD_COUNT == 51
    assert (f["odi_number"], f["make"], f["model"], f["model_year"]) == (1, 3, 4, 5)
    assert (f["component"], f["narrative"], f["product_type"]) == (11, 19, 45)


def test_FR_ING_02_complaint_deduped_by_odi_collects_components(complaints_fixture: Path) -> None:
    result = parse_complaints(complaints_fixture).collect()
    records = by_odi(result.records)
    # four source rows of ODI 11000001 become one record; the repeated ENGINE is collected once
    split = records["11000001"]
    assert split.components == ("ENGINE", "ELECTRICAL SYSTEM", "POWER TRAIN")
    assert split.row_count == 4
    assert split.first_row == 1
    assert [r.odi_number for r in result.records] == ["11000001", "11000002", "11000003", "11000012"]


def test_FR_ING_02_complaint_first_non_empty_value_wins_and_conflicts_counted(
    complaints_fixture: Path,
) -> None:
    result = parse_complaints(complaints_fixture).collect()
    split = by_odi(result.records)["11000001"]
    # row 3 carries a different narrative; the first row wins
    assert split.narrative == "The engine stalled at 40 mph on the highway and would not restart."
    # the incident date is empty on row 1 and filled on row 2: the first non-empty value is kept
    assert split.incident_date == date(2021, 3, 15)
    assert split.complaint_date == date(2021, 4, 5)
    assert (split.crash, split.fire, split.injuries, split.deaths) == (False, True, 1, 0)
    assert result.stats.conflicting_values == 1


def test_FR_ING_02_complaint_collects_all_vehicles_case_insensitive_dedupe(
    complaints_fixture: Path,
) -> None:
    two = by_odi(parse_complaints(complaints_fixture).collect().records)["11000012"]
    # rows 17-19: F-150, RANGER, and "Ford f-150" again (same vehicle, different case)
    assert two.vehicles == (
        ParsedVehicle("FORD", "F-150", 2020),
        ParsedVehicle("FORD", "RANGER", 2020),
    )
    assert two.components == ("ENGINE", "STEERING")


def test_FR_ING_02_wrong_field_count_row_rejected_with_reason(complaints_fixture: Path) -> None:
    rejected = parse_complaints(complaints_fixture).collect().rejected
    by_row = {r.row_number: r for r in rejected}
    assert by_row[7] == RejectedRow("complaints_sample.txt", 7, None, "expected 51 fields, found 50")
    assert by_row[8] == RejectedRow("complaints_sample.txt", 8, None, "expected 51 fields, found 52")


def test_FR_ING_02_bad_model_year_rejected(complaints_fixture: Path) -> None:
    by_row = {r.row_number: r for r in parse_complaints(complaints_fixture).collect().rejected}
    assert (by_row[9].field, by_row[9].reason) == ("model_year", "model year is not an integer")
    assert (by_row[10].field, by_row[10].reason) == ("model_year", "model year out of range")  # 9999
    assert (by_row[11].field, by_row[11].reason) == ("model_year", "missing model year")


def test_FR_ING_02_model_year_range_is_1950_to_2100(
    complaint_line: Callable[..., str], tmp_path: Path
) -> None:
    source = tmp_path / "c.txt"
    years = ["1949", "1950", "2100", "2101", "-2021", "20 21"]
    source.write_text(
        "\n".join(complaint_line(odi=str(100 + i), year=y) for i, y in enumerate(years)) + "\n",
        encoding="utf-8",
    )
    result = parse_complaints(source).collect()
    assert sorted(v.model_year for r in result.records for v in r.vehicles) == [1950, 2100]
    assert {r.row_number: r.reason for r in result.rejected} == {
        1: "model year out of range",
        4: "model year out of range",
        5: "model year is not an integer",
        6: "model year is not an integer",
    }


def test_FR_ING_02_three_missing_years_in_1000_rows_give_997_records(
    complaint_line: Callable[..., str], tmp_path: Path
) -> None:
    source = tmp_path / "thousand.txt"
    missing = {10, 500, 999}
    lines = [complaint_line(odi=str(5_000_000 + i), year="" if i in missing else "2022") for i in range(1000)]
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = parse_complaints(source).collect()
    assert len(result.records) == 997
    assert [(r.row_number, r.field, r.reason) for r in result.rejected] == [
        (11, "model_year", "missing model year"),
        (501, "model_year", "missing model year"),
        (1000, "model_year", "missing model year"),
    ]


def test_FR_ING_02_empty_narrative_rejected(complaints_fixture: Path) -> None:
    by_row = {r.row_number: r for r in parse_complaints(complaints_fixture).collect().rejected}
    assert (by_row[12].field, by_row[12].reason) == ("narrative", "missing narrative")


def test_FR_ING_02_invalid_odi_and_dates_rejected(complaints_fixture: Path) -> None:
    by_row = {r.row_number: r for r in parse_complaints(complaints_fixture).collect().rejected}
    assert (by_row[14].field, by_row[14].reason) == ("odi_number", "invalid ODI number")
    assert (by_row[16].field, by_row[16].reason) == ("complaint_date", "unparseable date")


def test_FR_ING_02_missing_required_fields_rejected_with_field_name(
    complaint_line: Callable[..., str], tmp_path: Path
) -> None:
    source = tmp_path / "c.txt"
    source.write_text(
        "\n".join(
            [
                complaint_line(odi=""),
                complaint_line(make=" "),
                complaint_line(model=""),
                complaint_line(component=""),
                complaint_line(ldate=""),
                complaint_line(injuries="-1"),
                complaint_line(deaths="two"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = parse_complaints(source).collect()
    assert result.records == []
    assert [(r.field, r.reason) for r in result.rejected] == [
        ("odi_number", "missing ODI number"),
        ("make", "missing make"),
        ("model", "missing model"),
        ("component", "missing component"),
        ("complaint_date", "missing complaint date"),
        ("injuries", "not a non-negative integer"),
        ("deaths", "not a non-negative integer"),
    ]


def test_FR_ING_02_invalid_flag_rejected(complaints_fixture: Path) -> None:
    by_row = {r.row_number: r for r in parse_complaints(complaints_fixture).collect().rejected}
    assert (by_row[20].field, by_row[20].reason) == ("crash", "expected Y or N")


def test_FR_ING_02_non_vehicle_product_type_is_skipped_not_rejected(complaints_fixture: Path) -> None:
    result = parse_complaints(complaints_fixture).collect()
    assert result.stats.rows_skipped_product_type == 1  # row 13, a tire complaint
    assert 13 not in {r.row_number for r in result.rejected}
    assert "11000010" not in by_odi(result.records)


def test_FR_ING_02_blank_lines_skipped_and_row_numbers_are_physical(complaints_fixture: Path) -> None:
    result = parse_complaints(complaints_fixture).collect()
    assert result.stats.blank_lines == 1  # line 15
    # line 16 comes after the blank line 15 and keeps its physical number
    assert 16 in {r.row_number for r in result.rejected}


def test_FR_ING_02_complaint_row_counts_add_up(complaints_fixture: Path) -> None:
    stats = parse_complaints(complaints_fixture).collect().stats
    assert stats.rows_read == 19  # 20 lines minus the blank one
    assert stats.rows_accepted == 9
    assert stats.rows_rejected == 9
    assert stats.rows_skipped_product_type == 1
    assert stats.rows_balance()
    assert (stats.records, stats.vehicles, stats.components) == (4, 5, 7)


def test_FR_ING_02_latin1_characters_decoded(complaints_fixture: Path) -> None:
    raw = complaints_fixture.read_bytes()
    assert b"\xfc" in raw  # the fixture really is Latin-1 (u with diaeresis is one byte)
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    else:
        raise AssertionError("fixture should not be valid UTF-8")
    expected = "Das Fahrzeug fuhr über eine Brücke & der Airbag löste nicht aus. Extra spaces here. Café"
    for encoding in ("auto", "latin-1"):
        record = by_odi(parse_complaints(complaints_fixture, encoding=encoding).collect().records)
        assert record["11000002"].narrative == expected
    assert parse_complaints(complaints_fixture).collect().stats.fallback_decoded_lines == 1


def test_FR_ING_02_utf8_file_decoded_without_mojibake(complaints_utf8_fixture: Path) -> None:
    result = parse_complaints(complaints_utf8_fixture).collect()
    assert result.stats.fallback_decoded_lines == 0
    assert result.records[0].narrative == "The steering wheel didn’t respond – it felt loose."
    # forcing Latin-1 on a UTF-8 file would give mojibake, which is why "auto" is the default
    forced = parse_complaints(complaints_utf8_fixture, encoding="latin-1").collect()
    assert "â" in forced.records[0].narrative


def test_FR_ING_02_html_entities_decoded_and_whitespace_normalised(complaints_fixture: Path) -> None:
    records = by_odi(parse_complaints(complaints_fixture).collect().records)
    assert "&amp;" not in records["11000002"].narrative
    assert "Extra spaces here." in records["11000002"].narrative  # "&#8195;" and runs of spaces collapse
    # row 1 has two leading and two trailing spaces in the file
    assert records["11000001"].narrative == records["11000001"].narrative.strip()


def test_FR_ING_02_embedded_quotes_kept_verbatim(complaints_fixture: Path) -> None:
    narrative = by_odi(parse_complaints(complaints_fixture).collect().records)["11000003"].narrative
    assert narrative == '"The brakes failed" he said; the tire read "P215/55R17" and the gap was 12" wide.'


def test_FR_ING_02_zip_input_streamed(
    complaints_fixture: Path, tmp_path: Path, zip_of: Callable[[Path, Path], Path]
) -> None:
    archive = zip_of(complaints_fixture, tmp_path)
    plain = parse_complaints(complaints_fixture).collect()
    zipped = parse_complaints(archive).collect()
    assert zipped.records == plain.records
    assert zipped.stats == plain.stats
    # rejections report the name of the file as downloaded (the zip) unless told otherwise
    assert {r.file_name for r in zipped.rejected} == {"complaints_sample.zip"}
    named = parse_complaints(archive, file_name="COMPLAINTS_RECEIVED_2025-2026.zip").collect()
    assert {r.file_name for r in named.rejected} == {"COMPLAINTS_RECEIVED_2025-2026.zip"}
    assert [r.row_number for r in named.rejected] == [r.row_number for r in plain.rejected]


def test_FR_ING_02_rerun_same_file_identical_output(
    complaints_fixture: Path, tmp_path: Path, zip_of: Callable[[Path, Path], Path]
) -> None:
    first = parse_complaints(complaints_fixture).collect()
    second = parse_complaints(complaints_fixture).collect()
    assert first.records == second.records
    assert first.rejected == second.rejected
    assert first.stats == second.stats
    zipped_twice = [parse_complaints(zip_of(complaints_fixture, tmp_path)).collect() for _ in range(2)]
    assert zipped_twice[0].records == zipped_twice[1].records == first.records


def test_FR_ING_02_row_filter_skips_rows_before_accumulating(complaints_fixture: Path) -> None:
    result = parse_complaints(
        complaints_fixture, row_filter=lambda make, model, year: make == "TESLA"
    ).collect()
    assert [r.odi_number for r in result.records] == ["11000002"]
    assert result.stats.rows_skipped_filter == 8  # the 9 accepted rows minus the single TESLA row
    assert result.stats.rows_balance()


def test_FR_ING_02_on_reject_callback_receives_rejections(complaints_fixture: Path) -> None:
    seen: list[RejectedRow] = []
    stream = parse_complaints(complaints_fixture, on_reject=seen.append)
    list(stream)
    assert len(seen) == 9
    assert stream.rejected == []
    assert stream.stats.rows_rejected == 9
