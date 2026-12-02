"""Helpers for the parser tests: fixture paths, zip packing and one-line row builders."""

from __future__ import annotations

import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.fixture
def complaints_fixture() -> Path:
    """Latin-1 complaint file: split rows, malformed rows, odd characters (see the file for each row)."""
    return FIXTURES / "complaints_sample.txt"


@pytest.fixture
def complaints_utf8_fixture() -> Path:
    """UTF-8 complaint file, the encoding NHTSA publishes today."""
    return FIXTURES / "complaints_utf8_sample.txt"


@pytest.fixture
def recalls_fixture() -> Path:
    """Latin-1 recall file with CRLF line endings, like the real file."""
    return FIXTURES / "recalls_sample.txt"


@pytest.fixture
def zip_of() -> Callable[[Path, Path], Path]:
    """Pack one file into ``<name>.zip`` inside a directory; returns the zip path."""

    def pack(source: Path, directory: Path) -> Path:
        target = directory / f"{source.stem}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(source, arcname=source.name)
        return target

    return pack


@pytest.fixture
def complaint_line() -> Callable[..., str]:
    """Build one 51-field complaint row; keyword arguments override the named fields."""

    def build(**overrides: str) -> str:
        fields = [""] * 51
        values = {
            "odi": "11000001",
            "make": "FORD",
            "model": "F-150",
            "year": "2021",
            "crash": "N",
            "fire": "N",
            "injuries": "0",
            "deaths": "0",
            "component": "ENGINE",
            "ldate": "20210405",
            "narrative": "The engine stalled.",
            "product": "V",
        }
        values.update(overrides)
        fields[1] = values["odi"]
        fields[3] = values["make"]
        fields[4] = values["model"]
        fields[5] = values["year"]
        fields[6] = values["crash"]
        fields[8] = values["fire"]
        fields[9] = values["injuries"]
        fields[10] = values["deaths"]
        fields[11] = values["component"]
        fields[16] = values["ldate"]
        fields[19] = values["narrative"]
        fields[45] = values["product"]
        return "\t".join(fields)

    return build


@pytest.fixture
def recall_line() -> Callable[..., str]:
    """Build one 29-field recall row; keyword arguments override the named fields."""

    def build(**overrides: str) -> str:
        fields = [""] * 29
        values = {
            "campaign": "23V456000",
            "make": "FORD",
            "model": "F-150",
            "year": "2023",
            "component": "ENGINE",
            "type": "V",
            "rcdate": "20230615",
            "defect": "A software error may cause a restart.",
        }
        values.update(overrides)
        fields[1] = values["campaign"]
        fields[2] = values["make"]
        fields[3] = values["model"]
        fields[4] = values["year"]
        fields[6] = values["component"]
        fields[10] = values["type"]
        fields[15] = values["rcdate"]
        fields[19] = values["defect"]
        return "\t".join(fields)

    return build
