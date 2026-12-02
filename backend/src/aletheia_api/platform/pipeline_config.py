"""Pipeline config files (FR-ADM-03, FR-GEN-07): versioned YAML in ``model/configs``.

This is the small loader the answer path needs. BE-16 adds listing, usage and activation on top.
A file is read once and validated; an invalid file raises ``ConfigError`` naming the file and field.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aletheia_api.retrieval.models import RetrievalSettings


class ConfigError(Exception):
    """A config file is missing or invalid. The message names the file and the field."""


class PipelineConfig(BaseModel):
    """One pipeline config: retrieval settings plus generation settings."""

    model_config = ConfigDict(frozen=True)

    name: str
    version: int = Field(ge=1)
    retrieval: RetrievalSettings
    prompt_versions: dict[str, str]
    temperature: float = Field(default=0.2, ge=0, le=1)
    max_answer_tokens: int = Field(default=600, ge=50, le=4000)

    @property
    def id(self) -> str:
        return f"{self.name}.v{self.version}"


@dataclass(frozen=True, slots=True)
class ConfigFile:
    """A validated config file: the settings, the raw mapping (for the database mirror) and the file hash."""

    config: PipelineConfig
    raw: dict[str, Any]
    sha256: str
    path: Path


def parse_config_file(path: Path) -> ConfigFile:
    """Read and validate one file. Raises ``ConfigError`` naming the file and the field (FR-ADM-03 AC 2)."""
    try:
        content = path.read_bytes()
        raw: Any = yaml.safe_load(content.decode("utf-8"))
    except OSError as exc:
        raise ConfigError(f"{path.name}: cannot be read ({type(exc).__name__})") from exc
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{path.name}: not valid YAML") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: expected a mapping at the top level")
    data: dict[str, Any] = {str(k): v for k, v in raw.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    try:
        config = PipelineConfig.model_validate({**data, "retrieval": RetrievalSettings.model_validate(data)})
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "(file)"
        raise ConfigError(f"{path.name}: field '{field}': {first['msg']}") from exc
    return ConfigFile(config, data, hashlib.sha256(content).hexdigest(), path)


def config_from_settings(name: str, version: int, settings: dict[str, Any]) -> PipelineConfig:
    """Rebuild a config from the settings stored in the database (file content minus name and version)."""
    data = {**settings, "name": name, "version": version}
    return PipelineConfig.model_validate({**data, "retrieval": RetrievalSettings.model_validate(data)})


def load_pipeline_config(config_id: str, directory: str | Path) -> PipelineConfig:
    """Load ``<directory>/<config_id>.yaml`` (e.g. ``hybrid-rerank.v1``)."""
    return parse_config_file(Path(directory) / f"{config_id}.yaml").config
