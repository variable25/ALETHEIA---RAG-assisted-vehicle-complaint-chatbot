"""Pipeline configs: files, database mirror, listing and activation (FR-ADM-03, FR-ADM-04; D-18).

* The YAML files in ``model/configs`` are the source. The first time a file is seen it is copied into
  ``pipeline_configs``. The API role can only INSERT and flip ``is_active``, so a row is never rewritten: a
  file that changed after it was loaded is reported as invalid ("add a new version"); the loaded one stays.
* An invalid file (bad YAML, a bad field, a file name that does not match ``name.vN``) is reported with the
  file and the field, logged, and **not offered** for activation (FR-ADM-03 AC 2).
* Exactly one config is active. Activation takes effect for the next question without a restart; an answer
  that is already streaming keeps the config it started with because ``ChatService`` reads it once.
  Activation is refused (409) while the embeddings of the config's strategy and model are incomplete.
* ``active()`` is what the chat uses: the active row, cached for 30 seconds, falling back to the default file
  when the database has no active config or cannot be read.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from aletheia_api.platform.pipeline_config import (
    ConfigError,
    PipelineConfig,
    config_from_settings,
    parse_config_file,
)
from aletheia_api.repositories.config_repo import ConfigRow
from aletheia_api.retrieval.models import RetrievalError

logger = logging.getLogger(__name__)

ACTIVE_TTL_S = 30.0
EMBEDDINGS_TTL_S = 60.0


class ConfigNotFoundError(Exception):
    """No config with this ID."""


class EmbeddingsIncompleteError(Exception):
    """The config's chunks do not all have an embedding yet (FR-ADM-04)."""


class ConfigData(Protocol):
    def rows(self) -> list[ConfigRow]: ...

    def insert(
        self, name: str, version: int, settings: dict[str, Any], file_path: str, sha256: str
    ) -> None: ...

    def activate(self, config_id: uuid.UUID) -> None: ...

    def embeddings_complete(self, strategy: str, model: str) -> bool: ...


@dataclass(frozen=True, slots=True)
class ConfigView:
    id: uuid.UUID
    name: str
    version: int
    file_path: str
    is_active: bool
    immutable: bool
    embeddings_complete: bool
    eval_runs: int
    settings: dict[str, Any]


def _stored_settings(raw: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in raw.items() if k not in ("name", "version")}


class ConfigRegistry:
    def __init__(
        self,
        repo: ConfigData,
        directory: str | Path,
        default_id: str,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._repo = repo
        self._dir = Path(directory)
        self._default_id = default_id
        self._clock = clock
        self._lock = threading.RLock()
        self._synced = False
        self._invalid: list[str] = []
        self._active: tuple[float, PipelineConfig] | None = None
        self._embeddings: dict[tuple[str, str], tuple[float, bool]] = {}
        self._fallback: PipelineConfig | None = None

    # -- files and mirror -----------------------------------------------------------------------

    def invalid_files(self) -> list[str]:
        """Messages (file and field) of the files that are not offered. Filled by ``sync``."""
        return list(self._invalid)

    def sync(self) -> None:
        """Copy new files into the database, report invalid or changed ones, keep one config active."""
        with self._lock:
            invalid: list[str] = []
            known = {row.key: row for row in self._repo.rows()}
            for path in sorted(self._dir.glob("*.yaml")):
                try:
                    parsed = parse_config_file(path)
                except ConfigError as exc:
                    invalid.append(str(exc))
                    continue
                config = parsed.config
                if path.stem != config.id:
                    invalid.append(
                        f"{path.name}: the file name must be '{config.id}.yaml' (name and version inside)"
                    )
                    continue
                if self._fallback is None and config.id == self._default_id:
                    self._fallback = config
                row = known.get(config.id)
                if row is None:
                    self._repo.insert(
                        config.name,
                        config.version,
                        _stored_settings(parsed.raw),
                        path.as_posix(),
                        parsed.sha256,
                    )
                elif row.file_sha256 != parsed.sha256:
                    invalid.append(
                        f"{path.name}: changed after it was loaded; add a new version instead"
                        + (" (it was used by an eval run)" if row.eval_runs else "")
                    )
            for message in invalid:
                logger.warning("config_invalid", extra={"detail": message})
            self._invalid = invalid
            rows = self._repo.rows()
            if rows and not any(row.is_active for row in rows):
                default = next((row for row in rows if row.key == self._default_id), None)
                if default is not None:
                    self._repo.activate(default.id)  # bootstrap: the chat needs an active config
                    logger.info("config_bootstrap_activated", extra={"config": default.key})
            self._active = None
            self._synced = True

    def _ensure_synced(self) -> None:
        with self._lock:
            if not self._synced:
                self.sync()

    # -- the chat's view ------------------------------------------------------------------------

    def active(self) -> PipelineConfig:
        """The active config. Never raises for a database problem: the default file is the fallback."""
        with self._lock:
            now = self._clock()
            if self._active is not None and now - self._active[0] < ACTIVE_TTL_S:
                return self._active[1]
            try:
                self._ensure_synced()
                row = next((r for r in self._repo.rows() if r.is_active), None)
                if row is not None:
                    config = config_from_settings(row.name, row.version, row.settings)
                    self._active = (now, config)
                    return config
            except (RetrievalError, ConfigError, ValueError) as exc:
                logger.warning("active_config_unavailable", extra={"error": type(exc).__name__})
            return self._default_file()

    def _default_file(self) -> PipelineConfig:
        if self._fallback is None:
            self._fallback = parse_config_file(self._dir / f"{self._default_id}.yaml").config
        return self._fallback

    # -- admin ----------------------------------------------------------------------------------

    def list(self) -> list[ConfigView]:
        with self._lock:
            self.sync()  # a new file shows up without a restart
            return [self._view(row) for row in self._repo.rows()]

    def activate(self, config_id: uuid.UUID) -> ConfigView:
        with self._lock:
            self._ensure_synced()
            row = next((r for r in self._repo.rows() if r.id == config_id), None)
            if row is None:
                raise ConfigNotFoundError(str(config_id))
            config = config_from_settings(row.name, row.version, row.settings)
            if not self._repo.embeddings_complete(
                config.retrieval.chunking_strategy, config.retrieval.embedding_model
            ):
                raise EmbeddingsIncompleteError(row.key)
            self._repo.activate(config_id)
            self._active = None
            updated = next(r for r in self._repo.rows() if r.id == config_id)
            return self._view(updated)

    def _view(self, row: ConfigRow) -> ConfigView:
        retrieval = config_from_settings(row.name, row.version, row.settings).retrieval
        return ConfigView(
            id=row.id,
            name=row.name,
            version=row.version,
            file_path=row.file_path,
            is_active=row.is_active,
            immutable=row.eval_runs > 0,
            embeddings_complete=self._embeddings_complete(
                retrieval.chunking_strategy, retrieval.embedding_model
            ),
            eval_runs=row.eval_runs,
            settings=row.settings,
        )

    def _embeddings_complete(self, strategy: str, model: str) -> bool:
        key = (strategy, model)
        now = self._clock()
        cached = self._embeddings.get(key)
        if cached is not None and now - cached[0] < EMBEDDINGS_TTL_S:
            return cached[1]
        value = self._repo.embeddings_complete(strategy, model)
        self._embeddings[key] = (now, value)
        return value
