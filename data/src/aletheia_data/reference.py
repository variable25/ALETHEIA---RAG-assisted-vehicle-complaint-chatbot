"""Reference data loaders: component taxonomy and make aliases (FR-ING-03), make deny-list (FR-ING-04).

The files live in ``data/reference/`` of the repository, outside the Python package. The directory is
resolved by :func:`reference_dir`:

1. the ``ALETHEIA_REFERENCE_DIR`` environment variable, if set (use this for installed packages or
   containers that copy the folder elsewhere);
2. otherwise ``<repo>/data/reference``, located relative to this file
   (``data/src/aletheia_data/reference.py`` -> ``parents[2] / "reference"``).

Both loaders also accept an explicit file path, which tests use to load small fixtures.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REFERENCE_DIR_ENV = "ALETHEIA_REFERENCE_DIR"
TAXONOMY_FILENAME = "component_taxonomy_v1.json"
DENY_LIST_FILENAME = "make_deny_list.txt"
MAKE_ALIASES_FILENAME = "make_aliases_v1.json"
MAX_TAXONOMY_VALUES = 20


class ReferenceDataError(ValueError):
    """A reference file is missing required content or is internally inconsistent."""


def reference_dir() -> Path:
    """Directory that holds the reference files (env override, else ``data/reference``)."""
    override = os.environ.get(REFERENCE_DIR_ENV)
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "reference"


def normalise_component_path(raw: str) -> tuple[str, ...]:
    """Split an NHTSA component string into upper-cased, whitespace-normalised segments.

    ``"Air Bags : Frontal:Driver  Side"`` -> ``("AIR BAGS", "FRONTAL", "DRIVER SIDE")``.
    Empty segments (for example from a trailing colon) are dropped.
    """
    segments = (" ".join(part.split()).upper() for part in raw.split(":"))
    return tuple(seg for seg in segments if seg)


def normalise_make(make: str) -> str:
    """Canonical comparison form of a make: whitespace collapsed, upper case."""
    return " ".join(make.split()).upper()


@dataclass(frozen=True)
class ComponentTaxonomy:
    """Versioned mapping from NHTSA component strings to at most 20 taxonomy values plus "Other".

    A rule is a segment prefix: ``"ELECTRICAL SYSTEM:PROPULSION SYSTEM"`` matches any component string
    whose first two colon-separated segments are those. When several rules match, the one with the
    most segments (the longest prefix) wins.
    """

    version: str
    other_value: str
    values: tuple[str, ...]
    rules: dict[tuple[str, ...], str] = field(default_factory=lambda: {})

    @property
    def taxonomy_values(self) -> tuple[str, ...]:
        """Every value that may be stored in ``record_components.component``: the declared values
        followed by the catch-all "Other"."""
        return (*self.values, self.other_value)

    def map_component_strict(self, raw: str) -> str | None:
        """Taxonomy value for ``raw``, or ``None`` when no rule matches (an *unmapped* string).

        A blank string also returns ``None``; the caller decides whether a missing component is
        worth reporting.
        """
        path = normalise_component_path(raw)
        for length in range(len(path), 0, -1):
            value = self.rules.get(path[:length])
            if value is not None:
                return value
        return None

    def map_component(self, raw: str) -> str:
        """Taxonomy value for ``raw``; strings no rule matches map to "Other"."""
        value = self.map_component_strict(raw)
        return self.other_value if value is None else value


@dataclass(frozen=True)
class MakeDenyList:
    """Makes excluded from the load scope (RV, trailer, heavy-truck, bus, motorcycle, equipment)."""

    version: str
    makes: frozenset[str]

    def is_denied_make(self, make: str) -> bool:
        """True if ``make`` (any case, any whitespace) exactly equals a deny-listed make."""
        return normalise_make(make) in self.makes


@dataclass(frozen=True)
class MakeAliases:
    """Versioned table that folds spelling variants of a make into one canonical make (FR-ING-03).

    ``aliases`` maps a variant to its canonical make, both in canonical form (upper case, whitespace
    collapsed). ``display`` holds the display spelling of makes that plain title case gets wrong
    (``BMW``, ``GMC``, ``McLaren``). Only the make column is folded; there is no model alias.
    """

    version: str
    aliases: dict[str, str] = field(default_factory=lambda: {})
    display: dict[str, str] = field(default_factory=lambda: {})

    def canonical_make(self, raw: str) -> str:
        """Canonical make for a source value: upper case, whitespace collapsed, alias folded."""
        canon = normalise_make(raw)
        return self.aliases.get(canon, canon)

    def display_override(self, canonical_make: str) -> str | None:
        """Display spelling for a canonical make, or ``None`` when title case is right."""
        return self.display.get(canonical_make)


def _require_str(obj: dict[str, Any], key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ReferenceDataError(f"{where}: '{key}' must be a non-empty string")
    return value


def load_component_taxonomy(path: Path | None = None) -> ComponentTaxonomy:
    """Load and validate the component taxonomy (default: ``component_taxonomy_v1.json``).

    Raises :class:`ReferenceDataError` for more than 20 values, a missing version, a rule that points
    at an undeclared value, an empty or duplicate rule prefix, or a declared value "Other".
    """
    file = path or reference_dir() / TAXONOMY_FILENAME
    where = str(file)
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReferenceDataError(f"{where}: cannot read taxonomy file: {exc}") from exc
    if not isinstance(data, dict):
        raise ReferenceDataError(f"{where}: top level must be an object")
    doc: dict[str, Any] = data

    version = _require_str(doc, "version", where)
    other_value = _require_str(doc, "other_value", where)
    raw_values = doc.get("values")
    if not isinstance(raw_values, list) or not all(isinstance(v, str) for v in raw_values):
        raise ReferenceDataError(f"{where}: 'values' must be a list of strings")
    values = tuple(str(v) for v in raw_values)
    if len(values) > MAX_TAXONOMY_VALUES:
        raise ReferenceDataError(f"{where}: {len(values)} values declared, at most {MAX_TAXONOMY_VALUES}")
    if len(set(values)) != len(values) or other_value in values:
        raise ReferenceDataError(f"{where}: values must be unique and must not repeat '{other_value}'")

    allowed = {*values, other_value}
    raw_rules = doc.get("rules")
    if not isinstance(raw_rules, list):
        raise ReferenceDataError(f"{where}: 'rules' must be a list")
    rules: dict[tuple[str, ...], str] = {}
    for item in raw_rules:
        if not isinstance(item, dict):
            raise ReferenceDataError(f"{where}: every rule must be an object")
        rule: dict[str, Any] = item
        prefix = normalise_component_path(_require_str(rule, "prefix", where))
        target = _require_str(rule, "value", where)
        if not prefix:
            raise ReferenceDataError(f"{where}: rule with empty prefix")
        if target not in allowed:
            raise ReferenceDataError(f"{where}: rule {prefix!r} targets undeclared value {target!r}")
        if prefix in rules:
            raise ReferenceDataError(f"{where}: duplicate rule prefix {prefix!r}")
        rules[prefix] = target
    return ComponentTaxonomy(version=version, other_value=other_value, values=values, rules=rules)


def load_make_deny_list(path: Path | None = None) -> MakeDenyList:
    """Load the make deny-list (default: ``make_deny_list.txt``).

    Format: one make per line; ``#`` starts a comment line; a ``# version: <label>`` line sets the
    version. Raises :class:`ReferenceDataError` if the version is missing or a make appears twice.
    """
    file = path or reference_dir() / DENY_LIST_FILENAME
    version: str | None = None
    makes: set[str] = set()
    try:
        lines = file.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ReferenceDataError(f"{file}: cannot read deny-list file: {exc}") from exc
    for number, line in enumerate(lines, start=1):
        text = line.strip()
        if not text:
            continue
        if text.startswith("#"):
            body = text.lstrip("#").strip()
            if body.lower().startswith("version:"):
                version = body.split(":", 1)[1].strip() or None
            continue
        make = normalise_make(text)
        if make in makes:
            raise ReferenceDataError(f"{file}:{number}: duplicate make {make!r}")
        makes.add(make)
    if version is None:
        raise ReferenceDataError(f"{file}: missing '# version: <label>' line")
    return MakeDenyList(version=version, makes=frozenset(makes))


def load_make_aliases(path: Path | None = None) -> MakeAliases:
    """Load and validate the make alias table (default: ``make_aliases_v1.json``).

    Raises :class:`ReferenceDataError` for a missing version, an empty or duplicate alias, an alias that
    equals its target, an alias chain (a target that is itself an alias), values that are not in
    canonical form, or a display spelling that is not the same text in a different case.
    """
    file = path or reference_dir() / MAKE_ALIASES_FILENAME
    where = str(file)
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReferenceDataError(f"{where}: cannot read make alias file: {exc}") from exc
    if not isinstance(data, dict):
        raise ReferenceDataError(f"{where}: top level must be an object")
    doc: dict[str, Any] = data
    version = _require_str(doc, "version", where)

    raw_aliases = doc.get("aliases")
    if not isinstance(raw_aliases, list):
        raise ReferenceDataError(f"{where}: 'aliases' must be a list")
    aliases: dict[str, str] = {}
    for item in raw_aliases:
        if not isinstance(item, dict):
            raise ReferenceDataError(f"{where}: every alias entry must be an object")
        entry: dict[str, Any] = item
        alias = _require_str(entry, "alias", where)
        target = _require_str(entry, "make", where)
        _require_str(entry, "basis", where)
        if alias != normalise_make(alias) or target != normalise_make(target):
            raise ReferenceDataError(f"{where}: alias {alias!r} -> {target!r} must be canonical upper case")
        if alias == target:
            raise ReferenceDataError(f"{where}: alias {alias!r} equals its target")
        if alias in aliases:
            raise ReferenceDataError(f"{where}: duplicate alias {alias!r}")
        aliases[alias] = target
    for alias, target in aliases.items():
        if target in aliases:
            raise ReferenceDataError(
                f"{where}: alias {alias!r} points at {target!r}, which is itself an alias"
            )

    raw_display = doc.get("display", {})
    if not isinstance(raw_display, dict):
        raise ReferenceDataError(f"{where}: 'display' must be an object")
    display: dict[str, str] = {}
    for key, value in raw_display.items():
        if not isinstance(value, str) or not value.strip():
            raise ReferenceDataError(f"{where}: display value for {key!r} must be a non-empty string")
        if key != normalise_make(key):
            raise ReferenceDataError(f"{where}: display key {key!r} must be canonical upper case")
        if value != value.strip() or value.upper() != key:
            raise ReferenceDataError(f"{where}: display {value!r} must be {key!r} in other letter case")
        display[key] = value
    return MakeAliases(version=version, aliases=aliases, display=display)
