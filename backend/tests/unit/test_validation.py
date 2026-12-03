"""Sentence splitting and citation / identifier checks (FR-GEN-03)."""

from __future__ import annotations

import uuid

import pytest
from aletheia_api.generation.context import PromptSource
from aletheia_api.generation.validation import SentenceSplitter, check_sentence
from aletheia_api.repositories.record_repo import RecordInfo
from aletheia_api.retrieval.models import ScoredChunk


def source(n: int, source_id: str, text: str, record_type: str = "recall") -> PromptSource:
    info = RecordInfo(
        record_id=f"{record_type}:{source_id}",
        type=record_type,
        source_id=source_id,
        title="t",
        vehicle_summary="v",
    )
    chunk = ScoredChunk(
        chunk_id=uuid.UUID(int=n), record_id=info.record_id, score=0.5, source="fused", text=text
    )
    return PromptSource(n=n, chunk=chunk, info=info)


SOURCES = [
    source(1, "23V456000", "Campaign 23V456000: the brake hose may leak."),
    source(2, "11633472", "ODI 11633472: the driver reported stalling.", "complaint"),
    *[source(n, f"20V00{n}000", f"other text {n}") for n in range(3, 7)],
]


def split_all(*chunks: str) -> list[str]:
    splitter = SentenceSplitter()
    out: list[str] = []
    for chunk in chunks:
        out += splitter.feed(chunk)
    return [*out, *splitter.flush()]


# --- splitter ---------------------------------------------------------------------------------


def test_FR_GEN_03_splitter_releases_a_sentence_only_when_the_next_one_starts() -> None:
    splitter = SentenceSplitter()
    assert splitter.feed("The hose leaks [1].") == []
    assert splitter.feed(" ") == []
    assert splitter.feed("It") == ["The hose leaks [1]. "]
    assert splitter.flush() == ["It"]


def test_FR_GEN_03_a_marker_split_over_chunks_is_never_cut() -> None:
    assert split_all("It leaks. [", "2] Next", " one.") == ["It leaks. [2] ", "Next one."]


def test_FR_GEN_03_decimals_and_identifiers_do_not_end_a_sentence() -> None:
    assert split_all("About 2.5 million cars, campaign 23V456000 [1]. Done.") == [
        "About 2.5 million cars, campaign 23V456000 [1]. ",
        "Done.",
    ]


@pytest.mark.parametrize("text", ["First! Second? Third.", "First!\nSecond?\n\nThird."])
def test_FR_GEN_03_splits_on_exclamation_question_and_newlines(text: str) -> None:
    assert len(split_all(text)) == 3


def test_FR_GEN_03_character_by_character_equals_one_piece() -> None:
    text = "A leaks [1][2]. B fails [3]. C ends."
    assert split_all(*text) == split_all(text)
    assert "".join(split_all(*text)) == text


def test_FR_GEN_03_flush_gives_the_held_last_sentence_but_nothing_for_blank_rest() -> None:
    splitter = SentenceSplitter()
    assert splitter.feed("Done. ") == []
    assert splitter.flush() == ["Done. "]
    assert splitter.flush() == []
    splitter.feed("   ")
    assert splitter.flush() == []


# --- (a) citation numbers ---------------------------------------------------------------------


def test_FR_GEN_03_citation_beyond_the_source_list_is_removed() -> None:
    # AC 1: a model output citing [7] with 6 sources
    check = check_sentence("The hose may leak [7].", SOURCES)
    assert check.text == "The hose may leak."
    assert check.invalid_numbers == [7]
    assert check.deliverable


def test_FR_GEN_03_valid_citations_stay_and_only_invalid_ones_go() -> None:
    check = check_sentence("It leaks [1][7] and stalls [2] [0].", SOURCES)
    assert check.text == "It leaks [1] and stalls [2]."
    assert check.invalid_numbers == [0, 7]


def test_FR_GEN_03_sentence_without_markers_is_unchanged() -> None:
    check = check_sentence("No markers here.", SOURCES)
    assert (check.text, check.invalid_numbers, check.unknown_identifiers) == ("No markers here.", [], [])


# --- (b) identifiers --------------------------------------------------------------------------


def test_FR_GEN_03_unknown_campaign_number_makes_the_sentence_undeliverable() -> None:
    # AC 2: campaign 99V999000 is in no source
    check = check_sentence("Recall 99V999000 covers the brakes [1].", SOURCES)
    assert check.unknown_identifiers == ["99V999000"]
    assert not check.deliverable


def test_FR_GEN_03_campaign_number_in_the_cited_source_passes() -> None:
    assert check_sentence("Recall 23V456000 covers the brakes [1].", SOURCES).deliverable


def test_FR_GEN_03_campaign_number_must_be_in_the_source_that_is_cited() -> None:
    # 23V456000 exists, but in source 1, not in source 3
    assert not check_sentence("Recall 23V456000 covers the brakes [3].", SOURCES).deliverable


def test_FR_GEN_03_without_a_valid_citation_any_provided_source_counts() -> None:
    assert check_sentence("Recall 23V456000 exists.", SOURCES).deliverable
    assert check_sentence("Recall 23V456000 exists [9].", SOURCES).deliverable  # [9] is removed first
    assert not check_sentence("Recall 99V999000 exists [9].", SOURCES).deliverable


def test_FR_GEN_03_odi_numbers_are_checked_too() -> None:
    assert check_sentence("Complaint 11633472 reports stalling [2].", SOURCES).deliverable
    check = check_sentence("Complaint 12345678 reports stalling [2].", SOURCES)
    assert check.unknown_identifiers == ["12345678"]


def test_FR_GEN_03_short_form_and_lowercase_campaign_numbers_are_matched_to_the_source() -> None:
    assert check_sentence("See 23v-456 [1].", SOURCES).deliverable  # 23V456000 in source 1
    assert not check_sentence("See 99v-999 [1].", SOURCES).deliverable


@pytest.mark.parametrize(
    "text",
    [
        "About 12,345,678 vehicles are affected [1].",  # a count with separators is not an ID
        "The fix takes 2.5 hours [1].",
        "Model year 2022 vehicles [1].",
        "Up to 1234567 vehicles [1].",  # 7 digits: not an ODI number
    ],
)
def test_FR_GEN_03_ordinary_numbers_are_not_treated_as_identifiers(text: str) -> None:
    assert check_sentence(text, SOURCES).unknown_identifiers == []


def test_FR_GEN_03_several_unknown_identifiers_are_listed_once_each() -> None:
    check = check_sentence("99V999000 and 99V999000 and 98V888000 [1].", SOURCES)
    assert check.unknown_identifiers == ["99V999000", "98V888000"]


# --- release eval QA-14: DE-010 and DE-001 ------------------------------------------------------
# Both answers name a recall number that is not in the cited complaint's *excerpt* but is in the
# complaint's narrative ("... NHTSA CAMPAIGN NUMBER: 22V702000 ..."). The text the model saw contains
# it, so the sentence is faithful and must stay; the same number with a source that does not have it
# in its text must go.

_NARRATIVE = (
    "Tesla Model Y 2022: Visibility. " + "x " * 200 + "THE CONTACT RECEIVED NOTIFICATION OF "
    "NHTSA CAMPAIGN NUMBER: 22V702000 (VISIBILITY) HOWEVER, THE PART TO DO THE RECALL WAS NOT AVAILABLE."
)
_DE_010 = "Der Rückruf 22V702000 betrifft beim Tesla Model Y 2022 den Bereich Sicht [1][3]."


def test_NFR_QUAL_05_identifier_in_the_narrative_of_the_cited_complaints_is_known() -> None:
    sources = [
        source(1, "11509980", _NARRATIVE, "complaint"),
        source(2, "22V050000", "Recall 22V050000: Visibility."),
        source(3, "11495112", _NARRATIVE, "complaint"),
    ]
    result = check_sentence(_DE_010, sources)
    assert result.unknown_identifiers == []
    assert result.deliverable


def test_NFR_QUAL_05_identifier_that_is_in_no_cited_source_is_removed_in_german_too() -> None:
    sources = [
        source(1, "11509980", "Tesla Model Y 2022: Visibility. The windshield wipers failed.", "complaint"),
        source(2, "22V702000", "Recall 22V702000: Visibility."),
        source(3, "11495112", "Tesla Model Y 2022: Visibility. The camera was blurred.", "complaint"),
    ]
    result = check_sentence(_DE_010, sources)
    assert result.unknown_identifiers == ["22V702000"]
    assert not result.deliverable


# --- full campaign numbers (manual test: "21V354" instead of 21V354000) --------------------------------


def test_FR_GEN_03_a_short_campaign_number_is_written_in_full_when_the_sources_have_it() -> None:
    sources = [source(1, "21V354000", "Recall 21V354000: the airbag may fail.")]
    result = check_sentence("Recall 21V354 covers the airbag [1].", sources)
    assert result.text == "Recall 21V354000 covers the airbag [1]."
    assert result.deliverable


def test_FR_GEN_03_a_full_campaign_number_is_left_as_it_is_and_an_unknown_short_one_is_removed() -> None:
    sources = [source(1, "21V354000", "Recall 21V354000: the airbag may fail.")]
    assert check_sentence("Recall 21V354000 [1].", sources).text == "Recall 21V354000 [1]."
    unknown = check_sentence("Recall 21V999 [1].", sources)
    assert unknown.unknown_identifiers == ["21V999"] and not unknown.deliverable
