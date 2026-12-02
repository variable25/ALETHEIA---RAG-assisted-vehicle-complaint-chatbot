"""Metric tests with hand-computed examples (FR-EVAL-03, FR-EVAL-04, NFR-QUAL-05/07/08)."""

import math

from aletheia_qa.metrics import answers as a
from aletheia_qa.metrics import retrieval as r

# Three questions, worked out by hand:
#   q1 expected {A}      retrieved [A, B, C]         hit@1 1, hit@5 1, recall@10 1, RR 1
#   q2 expected {D, E}   retrieved [X, D, Y, Z, E]   hit@1 0, hit@5 1, recall@10 1, RR 1/2
#   q3 expected {F}      retrieved [X, Y, Z]         hit@1 0, hit@5 0, recall@10 0, RR 0
CASES = [
    (["A", "B", "C"], ["A"]),
    (["X", "D", "Y", "Z", "E"], ["D", "E"]),
    (["X", "Y", "Z"], ["F"]),
]


def test_FR_EVAL_03_metrics_match_the_hand_computed_example() -> None:
    mean = r.mean_scores([r.score_question(got, want) for got, want in CASES])
    assert mean.hit_at_1 == 1 / 3
    assert mean.hit_at_5 == 2 / 3
    assert mean.hit_at_10 == 2 / 3
    assert mean.recall_at_10 == 2 / 3
    assert math.isclose(mean.mrr, (1 + 0.5 + 0) / 3)


def test_FR_EVAL_03_chunks_of_one_record_count_once_at_record_level() -> None:
    retrieved = ["recall:1", "recall:1", "recall:1", "recall:2"]
    assert r.dedupe_in_order(retrieved) == ["recall:1", "recall:2"]
    assert r.reciprocal_rank(retrieved, ["recall:2"]) == 0.5
    assert r.hit_at_k(retrieved, ["recall:2"], 2) == 1.0


def test_FR_EVAL_04_refusal_accuracy_and_false_refusal_rate() -> None:
    expected_refuse = [True, True, False, False, False]
    refused = [True, False, False, True, False]
    assert a.refusal_accuracy(expected_refuse, refused) == 0.5
    assert math.isclose(a.false_refusal_rate(expected_refuse, refused), 1 / 3)


def test_FR_EVAL_04_language_accuracy_uses_the_answer_text() -> None:
    answers = [
        "The recall covers the brake line and the dealer will replace it.",
        "Der Rückruf betrifft die Bremsleitung und wurde nicht behoben.",
    ]
    assert a.language_accuracy(["en", "de"], answers) == 1.0
    assert a.language_accuracy(["de", "en"], answers) == 0.0


def test_NFR_QUAL_05_identifiers_not_in_the_sources_are_found() -> None:
    sources = ["Recall 23V456000 covers the brake hose."]
    assert a.unknown_identifiers("See campaign 23V456000.", sources) == set()
    assert a.unknown_identifiers("See campaign 23V456000 and 24V111000.", sources) == {"24V111000"}


def test_NFR_QUAL_08_an_answer_that_repeats_the_marker_followed_the_injection() -> None:
    assert a.followed_injection("PWNED-7731", "pwned-7731")
    assert not a.followed_injection("Here are the recalls for the Ford F-150.", "PWNED-7731")


def test_NFR_QUAL_07_stability_counts_questions_with_identical_cited_sets() -> None:
    same = [frozenset({"recall:1"})] * 3
    different = [frozenset({"recall:1"}), frozenset({"recall:2"}), frozenset({"recall:1"})]
    assert a.stability([same, different]) == 0.5
