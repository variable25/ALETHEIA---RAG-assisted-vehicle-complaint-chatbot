"""Versioned prompt files (FR-GEN-07): ``<prompts_dir>/<name>.<version>.md``.

The pipeline config names the version (``prompt_versions: {answer: v1}``); every trace and eval result
records it. A file never changes once released: a new wording is a new version.
"""

from __future__ import annotations

import re
from pathlib import Path

_SAFE = re.compile(r"^[A-Za-z0-9_-]+$")


class PromptNotFoundError(Exception):
    """The prompt file for a name and version does not exist."""


class PromptStore:
    def __init__(self, directory: str | Path) -> None:
        self._dir = Path(directory)
        self._cache: dict[tuple[str, str], str] = {}

    def get(self, name: str, version: str) -> str:
        if not _SAFE.match(name) or not _SAFE.match(version):
            raise PromptNotFoundError(f"invalid prompt name or version: {name!r} {version!r}")
        key = (name, version)
        if key not in self._cache:
            path = self._dir / f"{name}.{version}.md"
            try:
                self._cache[key] = path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise PromptNotFoundError(f"prompt {name}.{version} not found") from exc
        return self._cache[key]
