import pytest
from aletheia_data.domain import (
    RecordType,
    complaint_id,
    extract_campaign_numbers,
    is_campaign_number,
    is_odi_number,
    make_content_hash,
    make_record_id,
    parse_record_id,
    recall_id,
)


def test_FR_ING_02_recall_id_format() -> None:
    assert recall_id("23V456000") == "recall:23V456000"
    assert recall_id(" 23v456000 ") == "recall:23V456000"


def test_FR_ING_02_complaint_id_format() -> None:
    assert complaint_id("11633472") == "complaint:11633472"


@pytest.mark.parametrize("bad", ["", "23V45600", "23V4560000", "2V456000", "V23456000", "23-456000", "ABC"])
def test_FR_ING_02_recall_id_rejects_bad_campaign(bad: str) -> None:
    assert not is_campaign_number(bad)
    with pytest.raises(ValueError, match="campaign"):
        recall_id(bad)


@pytest.mark.parametrize("bad", ["", "12a4", "-5", "1" * 13, "1 2"])
def test_FR_ING_02_complaint_id_rejects_bad_odi(bad: str) -> None:
    assert not is_odi_number(bad)
    with pytest.raises(ValueError, match="ODI"):
        complaint_id(bad)


def test_FR_ING_02_make_record_id_by_type() -> None:
    assert make_record_id(RecordType.RECALL, "23v456000") == "recall:23V456000"
    assert make_record_id("complaint", "11633472") == "complaint:11633472"
    with pytest.raises(ValueError):
        make_record_id(RecordType.RECALL, "11633472")
    with pytest.raises(ValueError):
        make_record_id(RecordType.COMPLAINT, "23V456000")
    with pytest.raises(ValueError):
        make_record_id("equipment", "1")


def test_FR_ING_02_parse_record_id_round_trip() -> None:
    for record_type, source_id in [(RecordType.RECALL, "23V456000"), (RecordType.COMPLAINT, "11633472")]:
        assert parse_record_id(make_record_id(record_type, source_id)) == (record_type, source_id)


@pytest.mark.parametrize(
    "bad", ["", "recall", "recall:", "recall:abc", "complaint:23V456000", "thing:1", ":1"]
)
def test_FR_ING_02_parse_record_id_rejects_malformed(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_record_id(bad)


def test_FR_RET_02_is_campaign_number_case_insensitive() -> None:
    assert is_campaign_number("23V456000")
    assert is_campaign_number("23v456000")
    assert is_campaign_number(" 23E123456 ")


def test_FR_RET_02_extract_campaign_numbers_from_question() -> None:
    assert extract_campaign_numbers("recall 23v456000 please") == ["23V456000"]


def test_FR_GEN_03_extract_campaign_numbers_order_and_dedupe() -> None:
    text = "See 22V111000, then 23V456000 (and 22V111000 again); also (19E222333)."
    assert extract_campaign_numbers(text) == ["22V111000", "23V456000", "19E222333"]


def test_FR_GEN_03_extract_campaign_numbers_ignores_glued_text() -> None:
    assert extract_campaign_numbers("123V456000 23V4560001 X23V456000 23V456000Y") == []
    assert extract_campaign_numbers("no identifiers here") == []
    assert extract_campaign_numbers("") == []


def test_FR_ING_05_content_hash_is_deterministic_sha256() -> None:
    first = make_content_hash("text", "a", 1, None)
    assert first == make_content_hash("text", "a", 1, None)
    assert len(first) == 64
    assert all(c in "0123456789abcdef" for c in first)


def test_FR_ING_05_content_hash_changes_with_text_or_fields() -> None:
    base = make_content_hash("text", "a")
    assert make_content_hash("text2", "a") != base
    assert make_content_hash("text", "b") != base
    assert make_content_hash("text") != base


def test_FR_ING_05_content_hash_field_boundaries_cannot_collide() -> None:
    assert make_content_hash("ab", "c") != make_content_hash("a", "bc")
    assert make_content_hash("a", "b", "c") != make_content_hash("a", "b\x00c")
    assert make_content_hash("a", "b", "") != make_content_hash("a", "b")
    assert make_content_hash("a", None) != make_content_hash("a", "")
    assert make_content_hash("a", 1) != make_content_hash("a", "1")
    assert make_content_hash("a", True) != make_content_hash("a", 1)


def test_FR_ING_05_content_hash_handles_unicode() -> None:
    assert make_content_hash("Bremsleitung für ä") == make_content_hash("Bremsleitung für ä")
    assert len(make_content_hash("\U0001f697")) == 64


@pytest.mark.parametrize("campaign", ["21V00B000", "21V00A000", "21v00n000"])
def test_FR_ING_02_campaign_numbers_with_letter_in_sequence_are_valid(campaign: str) -> None:
    assert is_campaign_number(campaign)
    assert recall_id(campaign) == f"recall:{campaign.upper()}"
    assert extract_campaign_numbers(f"see {campaign}") == [campaign.upper()]
