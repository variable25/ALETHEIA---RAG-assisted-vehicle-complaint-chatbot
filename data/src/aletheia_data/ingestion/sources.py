"""Configured NHTSA source files (FR-ING-01: URLs live in configuration, not in logic).

The defaults below are the four files named in docs/data-measurement.md. Every value can be overridden
from the environment with the `ALETHEIA_` prefix:

    ALETHEIA_SOURCE_URLS   JSON list or comma-separated list of URLs
    ALETHEIA_RAW_DIR       directory for the raw-data area (relative paths resolve against the working
                           directory, which is the repository root when run from the checkout)
"""

import json
import re
from pathlib import Path, PurePosixPath
from typing import Annotated
from urllib.parse import unquote, urlparse

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

NHTSA_BASE_URL = "https://static.nhtsa.gov/odi/ffdd"

DEFAULT_SOURCE_URLS: tuple[str, ...] = (
    f"{NHTSA_BASE_URL}/rcl/FLAT_RCL_POST_2010.zip",
    f"{NHTSA_BASE_URL}/cmpl/COMPLAINTS_RECEIVED_2015-2019.zip",
    f"{NHTSA_BASE_URL}/cmpl/COMPLAINTS_RECEIVED_2020-2024.zip",
    f"{NHTSA_BASE_URL}/cmpl/COMPLAINTS_RECEIVED_2025-2026.zip",
)

DEFAULT_RAW_DIR = Path("data/raw")

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]")


def file_name_from_url(url: str) -> str:
    """The file name part of a source URL, reduced to characters that are safe on every file system."""
    name = PurePosixPath(unquote(urlparse(url).path)).name
    name = _UNSAFE_FILENAME_CHARS.sub("_", name).lstrip(".")
    return name or "download"


class SourcesConfig(BaseSettings):
    """Where to download from and where to keep the raw files."""

    model_config = SettingsConfigDict(env_prefix="ALETHEIA_", extra="ignore", frozen=True)

    # NoDecode: the environment value is handed to the validator as a plain string, so a comma list works
    # as well as a JSON list.
    source_urls: Annotated[tuple[str, ...], NoDecode] = DEFAULT_SOURCE_URLS
    raw_dir: Path = DEFAULT_RAW_DIR

    @field_validator("source_urls", mode="before")
    @classmethod
    def _parse_urls(cls, value: object) -> object:
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("["):
                try:
                    value = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"source_urls is not valid JSON: {exc}") from exc
            else:
                value = [part for part in (p.strip() for p in text.split(",")) if part]
        return value

    @field_validator("source_urls", mode="after")
    @classmethod
    def _check_urls(cls, urls: tuple[str, ...]) -> tuple[str, ...]:
        if not urls:
            raise ValueError("at least one source URL is required")
        for url in urls:
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(f"not an http(s) URL: {url!r}")
        if len(set(urls)) != len(urls):
            raise ValueError("source URLs must be unique")
        return urls
