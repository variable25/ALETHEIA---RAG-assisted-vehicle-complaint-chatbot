"""Tests for the shared reader and helpers (FR-ING-02): line reading, zip handling, cleaning, validators."""

# ruff: noqa: RUF001  (typographic characters are the point of these tests)

from __future__ import annotations

import zipfile
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest
from aletheia_data.ingestion.parse_common import (
    ParseStats,
    RowRejected,
    SourceFileError,
    clean_text,
    parse_count,
    parse_date,
    parse_flag,
    parse_model_year,
    read_lines,
)
from aletheia_data.ingestion.parse_complaints import parse_complaints
from aletheia_data.ingestion.parse_recalls import parse_recalls


def test_FR_ING_02_zip_input_streamed_without_extracting(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("INNER.txt", "a\tb\nc\td\n")
    stats = ParseStats()
    assert list(read_lines(archive, "auto", stats)) == [(1, "a\tb"), (2, "c\td")]
    assert [p.name for p in tmp_path.iterdir()] == ["data.zip"]  # nothing was written next to it


def test_FR_ING_02_zip_with_several_files_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "two.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("a.txt", "x\n")
        z.writestr("b.txt", "y\n")
    with pytest.raises(SourceFileError, match="exactly one file"):
        list(read_lines(archive, "auto", ParseStats()))


def test_FR_ING_02_missing_file_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(SourceFileError, match="not a file"):
        list(read_lines(tmp_path / "absent.txt", "auto", ParseStats()))


def test_FR_ING_02_line_endings_and_trailing_empty_fields_preserved(tmp_path: Path) -> None:
    source = tmp_path / "f.txt"
    source.write_bytes(b"a\t\t\r\nb\tc\t\n\n\r\nlast\t")
    stats = ParseStats()
    assert list(read_lines(source, "auto", stats)) == [(1, "a\t\t"), (2, "b\tc\t"), (5, "last\t")]
    assert stats.blank_lines == 2


def test_FR_ING_02_utf8_bom_ignored(tmp_path: Path) -> None:
    source = tmp_path / "f.txt"
    source.write_bytes(b"\xef\xbb\xbfa\tb\n")
    assert list(read_lines(source, "auto", ParseStats())) == [(1, "a\tb")]


def test_FR_ING_02_mixed_encodings_decoded_per_line(tmp_path: Path) -> None:
    source = tmp_path / "f.txt"
    # line 1 UTF-8 (right single quote), line 2 Latin-1 (u with diaeresis), line 3 cp1252 (smart quote 0x92)
    source.write_bytes("it’s\n".encode() + b"Br\xfccke\n" + b"don\x92t\n")
    stats = ParseStats()
    assert [t for _, t in read_lines(source, "auto", stats)] == ["it’s", "Brücke", "don’t"]
    assert stats.fallback_decoded_lines == 2


def test_FR_ING_02_undefined_cp1252_byte_never_crashes(tmp_path: Path) -> None:
    source = tmp_path / "f.txt"
    source.write_bytes(b"x\x81y\n")  # 0x81 is undefined in cp1252 and invalid UTF-8
    assert [t for _, t in read_lines(source, "auto", ParseStats())] == ["x\x81y"]


def test_FR_ING_02_parse_stream_is_single_use(complaints_fixture: Path) -> None:
    stream = parse_complaints(complaints_fixture)
    assert len(list(stream)) == 4
    with pytest.raises(RuntimeError, match="only be iterated once"):
        iter(stream)


def test_FR_ING_02_stats_are_complete_after_iteration(
    complaints_fixture: Path, complaint_line: Callable[..., str]
) -> None:
    stream = parse_complaints(complaints_fixture)
    assert stream.stats.rows_read == 0  # nothing is read before the first record is requested
    list(stream)
    assert stream.stats.rows_read == 19
    assert stream.stats.rows_balance()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  a   b\t c \n", "a b c"),
        ("R&amp;D", "R&D"),
        ("a&#8195;b", "a b"),  # an entity-encoded em space is collapsed like any space
        ("non breaking", "non breaking"),
        ("quote \" and ' stay", "quote \" and ' stay"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_FR_ING_02_clean_text(raw: str, expected: str) -> None:
    assert clean_text(raw) == expected


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("", "missing model year"),
        ("  ", "missing model year"),
        ("abcd", "model year is not an integer"),
        ("20.1", "model year is not an integer"),
        ("1949", "model year out of range"),
        ("2101", "model year out of range"),
        ("9999", "model year out of range"),
    ],
)
def test_FR_ING_02_parse_model_year_rejections(raw: str, reason: str) -> None:
    with pytest.raises(RowRejected) as caught:
        parse_model_year(raw)
    assert (caught.value.field, caught.value.reason) == ("model_year", reason)


def test_FR_ING_02_parse_model_year_accepts_range() -> None:
    assert [parse_model_year(v) for v in (" 1950 ", "2019", "2100")] == [1950, 2019, 2100]


def test_FR_ING_02_parse_date() -> None:
    assert parse_date("20230615", "report_date", required=True) == date(2023, 6, 15)
    assert parse_date("", "incident_date", required=False) is None
    for bad in ("20231301", "20230230", "2023-06-15", "0", "00000000", "2023061"):
        with pytest.raises(RowRejected, match="unparseable date"):
            parse_date(bad, "report_date", required=True)
    with pytest.raises(RowRejected, match="missing report date"):
        parse_date(" ", "report_date", required=True)


def test_FR_ING_02_parse_flag_and_count() -> None:
    assert [parse_flag(v, "crash") for v in ("Y", "y", "N", "")] == [True, True, False, False]
    with pytest.raises(RowRejected, match="expected Y or N"):
        parse_flag("maybe", "crash")
    assert parse_count("", "injuries", maximum=10) is None
    assert parse_count(" 7 ", "injuries", maximum=10) == 7
    for bad in ("-1", "1.5", "x"):
        with pytest.raises(RowRejected, match="not a non-negative integer"):
            parse_count(bad, "injuries", maximum=10)
    with pytest.raises(RowRejected, match="number out of range"):
        parse_count("11", "injuries", maximum=10)


def _make_zip(path: Path, text: str) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("INNER.txt", text)


def test_FR_ING_02_truncated_zip_raises_clear_error(tmp_path: Path) -> None:
    good = tmp_path / "good.zip"
    _make_zip(good, "a\tb\n" * 500)
    truncated = tmp_path / "cut.zip"
    truncated.write_bytes(good.read_bytes()[:-30])
    with pytest.raises(SourceFileError, match="not a valid zip"):
        list(read_lines(truncated, "auto", ParseStats()))
    with pytest.raises(SourceFileError, match="not a valid zip"):
        parse_complaints(truncated).collect()


@pytest.mark.parametrize("name", ["junk.zip", "junk.bin"])
def test_FR_ING_02_zip_signature_with_garbage_raises_clear_error(tmp_path: Path, name: str) -> None:
    source = tmp_path / name
    source.write_bytes(b"PK\x03\x04" + b"garbage" * 20)
    with pytest.raises(SourceFileError, match="not a valid zip"):
        list(read_lines(source, "auto", ParseStats()))


def test_FR_ING_02_text_file_named_zip_raises_clear_error(tmp_path: Path) -> None:
    source = tmp_path / "plain.zip"
    source.write_text("a\tb\n", encoding="utf-8")
    with pytest.raises(SourceFileError, match="not a valid zip"):
        list(read_lines(source, "auto", ParseStats()))


def test_FR_ING_02_corrupt_zip_member_raises_clear_error_mid_stream(tmp_path: Path) -> None:
    # incompressible text so the deflate stream is long, then flip bytes in the middle of it
    text = "".join(f"{(i * 2654435761) % 4294967296:x}\tvalue\n" for i in range(5000))
    source = tmp_path / "bad.zip"
    _make_zip(source, text)
    data = bytearray(source.read_bytes())
    middle = len(data) // 2
    data[middle : middle + 40] = bytes(40)
    source.write_bytes(bytes(data))
    stats = ParseStats()
    with pytest.raises(SourceFileError, match=r"cannot read bad.zip"):
        list(read_lines(source, "auto", stats))
    assert stats.blank_lines == 0


def test_FR_ING_02_empty_file_raises_no_data_rows(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    with pytest.raises(SourceFileError, match="file has no data rows"):
        list(read_lines(empty, "auto", ParseStats()))
    with pytest.raises(SourceFileError, match="file has no data rows"):
        parse_complaints(empty).collect()
    blank = tmp_path / "blank.txt"
    blank.write_bytes(b"\n\r\n  \n")
    with pytest.raises(SourceFileError, match="file has no data rows"):
        list(read_lines(blank, "auto", ParseStats()))


def test_FR_ING_02_empty_zip_member_raises_no_data_rows(tmp_path: Path) -> None:
    source = tmp_path / "empty.zip"
    _make_zip(source, "")
    with pytest.raises(SourceFileError, match="file has no data rows"):
        list(read_lines(source, "auto", ParseStats()))


def test_FR_ING_02_missing_path_raises_eagerly_from_parsers(tmp_path: Path) -> None:
    # no iteration needed: the error is raised when the parser is called
    with pytest.raises(SourceFileError, match="not a file"):
        parse_complaints(tmp_path / "absent.txt")
    with pytest.raises(SourceFileError, match="not a file"):
        parse_recalls(tmp_path / "absent.txt")
