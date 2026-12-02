"""Price table and cost calculation (FR-OBS-02). Prices are EUR per 1,000 tokens."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import cast

import yaml
from pydantic import BaseModel, ConfigDict, Field

from aletheia_model.types import Usage

logger = logging.getLogger(__name__)

_ZERO = Decimal(0)
_THOUSAND = Decimal(1000)


class ModelPrice(BaseModel):
    """EUR price per 1,000 input and output tokens of one model."""

    model_config = ConfigDict(frozen=True)

    input_per_1k: Decimal = Field(ge=0)
    output_per_1k: Decimal = Field(ge=0)


def _to_decimal(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(f"price must be a number, got {value!r}")
    try:
        return Decimal(str(value))
    except InvalidOperation:
        raise ValueError(f"price must be a number, got {value!r}") from None


class PriceTable:
    """Maps a model ID to its price. An unknown model costs 0 and is logged (never blocks a call)."""

    def __init__(self, prices: Mapping[str, ModelPrice]) -> None:
        self.prices: dict[str, ModelPrice] = dict(prices)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Mapping[str, object]]) -> PriceTable:
        """Build from ``{model_id: {"input_per_1k": x, "output_per_1k": y}}``."""
        prices: dict[str, ModelPrice] = {}
        for model_id, entry in data.items():
            try:
                prices[model_id] = ModelPrice(
                    input_per_1k=_to_decimal(entry["input_per_1k"]),
                    output_per_1k=_to_decimal(entry["output_per_1k"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid price entry for model {model_id!r}: {exc}") from exc
        return cls(prices)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PriceTable:
        """Load a YAML file, either a flat mapping or nested under a top-level ``prices:`` key."""
        raw = cast(object, yaml.safe_load(Path(path).read_text(encoding="utf-8")))
        if isinstance(raw, dict) and "prices" in raw:
            raw = cast(dict[str, object], raw)["prices"]
        if not isinstance(raw, dict):
            raise ValueError(f"price table {path} must be a mapping of model id to prices")
        entries = cast(dict[str, object], raw)
        data: dict[str, Mapping[str, object]] = {}
        for model_id, entry in entries.items():
            if not isinstance(entry, dict):
                raise ValueError(f"invalid price entry for model {model_id!r} in {path}")
            data[model_id] = cast(dict[str, object], entry)
        return cls.from_mapping(data)

    def cost(self, model_id: str, usage: Usage) -> Decimal:
        """Cost in EUR of ``usage`` on ``model_id``; 0 (with a warning) for an unknown model."""
        price = self.prices.get(model_id)
        if price is None:
            logger.warning("no price for model %r, counting its cost as 0", model_id)
            return _ZERO
        return (
            Decimal(usage.input_tokens) * price.input_per_1k
            + Decimal(usage.output_tokens) * price.output_per_1k
        ) / _THOUSAND


def default_price_table() -> PriceTable:
    """Built-in prices, used when no price table is configured."""
    free = ModelPrice(input_per_1k=_ZERO, output_per_1k=_ZERO)
    return PriceTable(
        {
            # Local models cost nothing per call.
            "qwen2.5:7b-instruct": free,
            "bge-m3": free,
            "bge-reranker-v2-m3": free,
            # Mistral Small, EUR per 1k tokens.
            # TODO: verify against Mistral's price list before deploy (BE-03).
            "mistral-small": ModelPrice(input_per_1k=Decimal("0.0001"), output_per_1k=Decimal("0.0003")),
            "mistral-small-latest": ModelPrice(
                input_per_1k=Decimal("0.0001"), output_per_1k=Decimal("0.0003")
            ),
        }
    )
