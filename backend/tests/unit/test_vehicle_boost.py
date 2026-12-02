"""Vehicle named in the question and the extra searches it triggers (FR-RET-02)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest
from aletheia_api.retrieval.hybrid import HybridRetriever
from aletheia_api.retrieval.models import Filters, RetrievalError, RetrievalSettings, ScoredChunk
from aletheia_api.retrieval.vehicle import VehicleCatalog, VehicleMention, mentions_recall

PAIRS = [
    ("BMW", "Z4"),
    ("BMW", "Z4 M40I"),
    ("BMW", "X5"),
    ("MERCEDES-BENZ", "G 550"),
    ("MERCEDES-BENZ", "AMG GLC43"),
    ("MERCEDES-BENZ", "GLC"),
    ("FORD", "MUSTANG MACH E"),
    ("FORD", "EXPLORER"),
    ("VOLKSWAGEN", "ID.4"),
    ("HYUNDAI", "SANTA FE"),
    ("HYUNDAI", "SANTA FE HYBRID"),
    ("TESLA", "MODEL 3"),
]


def catalog() -> VehicleCatalog:
    return VehicleCatalog(PAIRS)


# --- finding the vehicle ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is the visibility recall for the BMW Z4 2022?", VehicleMention("BMW", "Z4", 2022)),
        ("Recall for the Mercedes-Benz G 550 2021?", VehicleMention("MERCEDES-BENZ", "G 550", 2021)),
        (
            "Which recall covers the Mercedes-Benz AMG GLC43 2021?",
            VehicleMention("MERCEDES-BENZ", "AMG GLC43", 2021),
        ),
        ("Ford Mustang Mach-E 2022 electrical problems", VehicleMention("FORD", "MUSTANG MACH E", 2022)),
        (
            "Is there a recall for the Volkswagen ID.4 2021 concerning brakes?",
            VehicleMention("VOLKSWAGEN", "ID.4", 2021),
        ),
        ("Hyundai Santa Fe Hybrid 2021 airbags", VehicleMention("HYUNDAI", "SANTA FE HYBRID", 2021)),
        ("Hyundai Santa Fe 2021 airbags", VehicleMention("HYUNDAI", "SANTA FE", 2021)),
        ("tesla model 3 brakes", VehicleMention("TESLA", "MODEL 3", None)),
    ],
)
def test_FR_RET_02_the_vehicle_of_a_question_is_found(question: str, expected: VehicleMention) -> None:
    assert catalog().find(question) == expected


def test_FR_RET_02_a_model_inside_a_longer_word_does_not_match() -> None:
    # "GLC" must not match "GLC43" and "X5" must not match "X50"; the make alone is not enough.
    assert catalog().find("Mercedes-Benz GLC43 2021") is None
    assert catalog().find("BMW X50 2021") is None
    assert catalog().find("Which BMW has brake problems?") is None


def test_FR_RET_02_a_model_of_another_make_is_not_used() -> None:
    assert catalog().find("Ford Z4 2021") is None


def test_FR_RET_02_the_year_comes_from_the_texts_and_only_2019_to_2025() -> None:
    assert catalog().find("BMW Z4 2018") == VehicleMention("BMW", "Z4", None)
    assert catalog().find("BMW Z4 11620221") == VehicleMention("BMW", "Z4", None)
    assert catalog().find("BMW Z4", "in 2023") == VehicleMention("BMW", "Z4", 2023)


def test_FR_RET_02_the_english_translation_can_name_the_vehicle() -> None:
    assert catalog().find("Rückruf für den BMW Z4", "recall for the BMW Z4 2022") == VehicleMention(
        "BMW", "Z4", 2022
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Is there a recall for the Z4?", True),
        ("What was recalled?", True),
        ("Gibt es einen Rückruf?", True),
        ("Gibt es einen Rueckruf?", True),
        ("Are there brake complaints?", False),
    ],
)
def test_FR_RET_02_recall_intent(text: str, expected: bool) -> None:
    assert mentions_recall(text) is expected


# --- the extra searches -----------------------------------------------------------------------


def cid(n: int) -> uuid.UUID:
    return uuid.UUID(int=n)


def hit(n: int, source: str, record: str) -> ScoredChunk:
    return ScoredChunk(chunk_id=cid(n), record_id=record, score=0.5, source=source)  # type: ignore[arg-type]


@dataclass
class Repo:
    plain_vector: list[ScoredChunk] = field(default_factory=list)
    plain_fts: list[ScoredChunk] = field(default_factory=list)
    vehicle_vector: list[ScoredChunk] = field(default_factory=list)
    vehicle_fts: list[ScoredChunk] = field(default_factory=list)
    calls: list[tuple[str, Filters, int, bool]] = field(default_factory=list)

    def allowed_exists(self, filters: Filters) -> bool:
        return True

    def vector_search(
        self,
        qvec: Sequence[float],
        filters: Filters,
        k: int,
        strategy: str,
        model: str,
        ef_search: int,
        max_scan_tuples: int,
        only_recalls: bool = False,
    ) -> list[ScoredChunk]:
        self.calls.append(("vector", filters, k, only_recalls))
        return list(self.vehicle_vector if filters.model else self.plain_vector)

    def fulltext_search(
        self, q_en: str, filters: Filters, k: int, strategy: str, match_any: bool, only_recalls: bool = False
    ) -> list[ScoredChunk]:
        self.calls.append(("fts", filters, k, only_recalls))
        return list(self.vehicle_fts if filters.model else self.plain_fts)

    def find_by_source_id(self, *args: Any) -> list[ScoredChunk]:
        return []


class Embedder:
    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


def retriever(repo: Repo, cfg: RetrievalSettings, cat: Any = None) -> HybridRetriever:
    source = cat if cat is not None else catalog
    return HybridRetriever(repo, Embedder(), lambda: cfg, vehicles=source)  # type: ignore[arg-type]


def cfg_with(**kw: Any) -> RetrievalSettings:
    return RetrievalSettings(vehicle_boost=True, vehicle_boost_k=7, **kw)


async def test_FR_RET_02_a_named_vehicle_adds_two_searches_limited_to_it() -> None:
    repo = Repo(
        plain_vector=[hit(1, "vector", "complaint:1")],
        vehicle_vector=[hit(2, "vector", "recall:23V099000")],
        vehicle_fts=[hit(2, "fts", "recall:23V099000")],
    )
    result = await retriever(repo, cfg_with()).retrieve(
        "What is the visibility recall for the BMW Z4 2022?", None, Filters()
    )

    narrowed = [c for c in repo.calls if c[1].model == "Z4"]
    assert sorted(c[0] for c in narrowed) == ["fts", "vector"]
    for _, filters, k, only_recalls in narrowed:
        assert (filters.make, filters.model, filters.year_from, filters.year_to) == ("BMW", "Z4", 2022, 2022)
        assert k == 7
        assert only_recalls is True  # the question says "recall"
    # in both extra lists at rank 1: it beats the chunk that only the normal search found
    assert [c.record_id for c in result][:2] == ["recall:23V099000", "complaint:1"]


async def test_FR_RET_02_without_the_word_recall_the_extra_searches_look_at_everything() -> None:
    repo = Repo()
    await retriever(repo, cfg_with()).retrieve("Brake problems on the BMW Z4 2022?", None, Filters())
    assert [c[3] for c in repo.calls if c[1].model == "Z4"] == [False, False]


async def test_FR_RET_02_the_users_own_filters_stay_in_the_extra_searches() -> None:
    repo = Repo()
    filters = Filters(make="BMW", components=["VISIBILITY"])
    await retriever(repo, cfg_with()).retrieve("Recall for the BMW Z4 2022", None, filters)
    narrowed = [c[1] for c in repo.calls if c[1].model == "Z4"]
    assert narrowed and all(f.components == ["VISIBILITY"] and f.make == "BMW" for f in narrowed)


async def test_FR_RET_02_a_vehicle_that_contradicts_a_user_filter_adds_nothing() -> None:
    repo = Repo()
    await retriever(repo, cfg_with()).retrieve("Recall for the BMW Z4 2022", None, Filters(make="FORD"))
    assert all(c[1].model is None for c in repo.calls)
    repo = Repo()
    await retriever(repo, cfg_with()).retrieve("Recall for the BMW Z4 2022", None, Filters(year_to=2021))
    assert all(c[1].model is None for c in repo.calls)


async def test_FR_RET_02_boost_off_or_no_vehicle_means_only_the_normal_searches() -> None:
    off = Repo()
    await retriever(off, RetrievalSettings(vehicle_boost=False)).retrieve(
        "recall BMW Z4 2022", None, Filters()
    )
    assert len(off.calls) == 2
    none_named = Repo()
    await retriever(none_named, cfg_with()).retrieve("Which recalls exist?", None, Filters())
    assert len(none_named.calls) == 2


async def test_FR_RET_02_an_unreadable_vehicle_catalog_does_not_break_the_question() -> None:
    def broken() -> VehicleCatalog:
        raise RetrievalError("db down")

    repo = Repo(plain_vector=[hit(1, "vector", "complaint:1")])
    result = await retriever(repo, cfg_with(), broken).retrieve("recall BMW Z4 2022", None, Filters())
    assert [c.record_id for c in result] == ["complaint:1"]
    assert len(repo.calls) == 2
