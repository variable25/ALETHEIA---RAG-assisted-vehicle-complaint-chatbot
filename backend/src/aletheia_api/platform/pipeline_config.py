"""Pipeline config files (FR-ADM-03, FR-GEN-07): versioned YAML in ``model/configs``.

This is the small loader the answer path needs. BE-16 adds listing, usage and activation on top.
A file is read once and validated; an invalid file raises ``ConfigError`` naming the file and field.
"""

from __future__ import annotations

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


def load_pipeline_config(config_id: str, directory: str | Path) -> PipelineConfig:
    """Load ``<directory>/<config_id>.yaml`` (e.g. ``hybrid-rerank.v1``)."""
    path = Path(directory) / f"{config_id}.yaml"
    try:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"{path.name}: cannot be read ({type(exc).__name__})") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: not valid YAML") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: expected a mapping at the top level")
    data: dict[str, Any] = {str(k): v for k, v in raw.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    try:
        return PipelineConfig.model_validate({**data, "retrieval": RetrievalSettings.model_validate(data)})
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "(file)"
        raise ConfigError(f"{path.name}: field '{field}': {first['msg']}") from exc
