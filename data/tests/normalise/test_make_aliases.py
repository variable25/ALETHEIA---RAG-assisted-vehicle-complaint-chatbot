"""Tests for the make alias table and its loader (FR-ING-03 criterion 1: one make per maker)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from aletheia_data.reference import (
    MAKE_ALIASES_FILENAME,
    ReferenceDataError,
    load_make_aliases,
    load_make_deny_list,
    reference_dir,
)


def _write(path: Path, doc: dict[str, object]) -> Path:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _doc(**overrides: object) -> dict[str, object]:
    doc: dict[str, object] = {
        "version": "t",
        "aliases": [{"alias": "MERCEDES BENZ", "make": "MERCEDES-BENZ", "basis": "seen"}],
        "display": {"BMW": "BMW"},
    }
    doc.update(overrides)
    return doc


def test_FR_ING_03_alias_file_loads_with_version() -> None:
    aliases = load_make_aliases()
    assert aliases.version == "v1"
    assert (reference_dir() / MAKE_ALIASES_FILENAME).is_file()


def test_FR_ING_03_observed_mercedes_variants_fold_into_one_make() -> None:
    aliases = load_make_aliases()
    for raw in ("MERCEDES-BENZ", "MERCEDES BENZ", "Mercedes Benz", "  mercedes   benz ", "MERCEDES"):
        assert aliases.canonical_make(raw) == "MERCEDES-BENZ", raw


def test_FR_ING_03_canonical_make_ignores_case_and_whitespace() -> None:
    aliases = load_make_aliases()
    assert aliases.canonical_make("Ford") == "FORD"
    assert aliases.canonical_make("  FORD  ") == "FORD"
    assert aliases.canonical_make("land   rover") == "LAND ROVER"


def test_FR_ING_03_unlisted_make_is_only_canonicalised() -> None:
    assert load_make_aliases().canonical_make("Tesla") == "TESLA"


def test_FR_ING_03_every_alias_is_canonical_and_never_points_at_a_denied_make() -> None:
    aliases = load_make_aliases()
    deny = load_make_deny_list()
    assert aliases.aliases
    for alias, target in aliases.aliases.items():
        assert alias == " ".join(alias.split()).upper()
        assert target == " ".join(target.split()).upper()
        assert alias != target
        assert target not in aliases.aliases, "alias chains are not allowed"
        assert not deny.is_denied_make(target), f"{alias} folds into denied make {target}"
        assert not deny.is_denied_make(alias), f"alias {alias} of a car make is on the deny-list"


def test_FR_ING_03_display_overrides_only_change_letter_case() -> None:
    aliases = load_make_aliases()
    assert aliases.display_override("BMW") == "BMW"
    assert aliases.display_override("MCLAREN") == "McLaren"
    assert aliases.display_override("FORD") is None
    for key, value in aliases.display.items():
        assert value.upper() == key


def test_FR_ING_03_loader_rejects_missing_version(tmp_path: Path) -> None:
    doc = _doc()
    del doc["version"]
    with pytest.raises(ReferenceDataError, match="version"):
        load_make_aliases(_write(tmp_path / "a.json", doc))


def test_FR_ING_03_loader_rejects_duplicate_alias(tmp_path: Path) -> None:
    entry = {"alias": "VW", "make": "VOLKSWAGEN", "basis": "x"}
    with pytest.raises(ReferenceDataError, match="duplicate alias"):
        load_make_aliases(_write(tmp_path / "a.json", _doc(aliases=[entry, entry])))


def test_FR_ING_03_loader_rejects_alias_equal_to_target(tmp_path: Path) -> None:
    entry = {"alias": "FORD", "make": "FORD", "basis": "x"}
    with pytest.raises(ReferenceDataError, match="equals its target"):
        load_make_aliases(_write(tmp_path / "a.json", _doc(aliases=[entry])))


def test_FR_ING_03_loader_rejects_alias_chain(tmp_path: Path) -> None:
    entries = [
        {"alias": "A B", "make": "AB", "basis": "x"},
        {"alias": "AB", "make": "ABC", "basis": "x"},
    ]
    with pytest.raises(ReferenceDataError, match="itself an alias"):
        load_make_aliases(_write(tmp_path / "a.json", _doc(aliases=entries)))


def test_FR_ING_03_loader_rejects_non_canonical_and_basis_less_entries(tmp_path: Path) -> None:
    lower = [{"alias": "vw", "make": "VOLKSWAGEN", "basis": "x"}]
    with pytest.raises(ReferenceDataError, match="canonical"):
        load_make_aliases(_write(tmp_path / "a.json", _doc(aliases=lower)))
    no_basis = [{"alias": "VW", "make": "VOLKSWAGEN"}]
    with pytest.raises(ReferenceDataError, match="basis"):
        load_make_aliases(_write(tmp_path / "b.json", _doc(aliases=no_basis)))


def test_FR_ING_03_loader_rejects_display_that_changes_the_letters(tmp_path: Path) -> None:
    with pytest.raises(ReferenceDataError, match="other letter case"):
        load_make_aliases(_write(tmp_path / "a.json", _doc(display={"BMW": "Bayerische"})))
    with pytest.raises(ReferenceDataError, match="canonical"):
        load_make_aliases(_write(tmp_path / "b.json", _doc(display={"bmw": "BMW"})))


def test_FR_ING_03_loader_rejects_unreadable_or_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(ReferenceDataError):
        load_make_aliases(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{nope", encoding="utf-8")
    with pytest.raises(ReferenceDataError):
        load_make_aliases(broken)
    with pytest.raises(ReferenceDataError, match="aliases"):
        load_make_aliases(_write(tmp_path / "c.json", {"version": "t", "aliases": "x"}))
