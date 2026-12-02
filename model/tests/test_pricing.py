import logging
from decimal import Decimal
from pathlib import Path

import pytest
from aletheia_model import ModelPrice, PriceTable, Usage, default_price_table


def test_FR_OBS_02_cost_from_price_table() -> None:
    table = PriceTable({"m": ModelPrice(input_per_1k=Decimal("0.002"), output_per_1k=Decimal("0.006"))})
    cost = table.cost("m", Usage(input_tokens=1500, output_tokens=500))
    assert cost == Decimal("0.003") + Decimal("0.003")


def test_FR_OBS_02_cost_is_decimal_exact() -> None:
    cost = default_price_table().cost("mistral-small", Usage(input_tokens=1000, output_tokens=2000))
    assert cost == Decimal("0.0007")


def test_FR_OBS_02_unknown_model_costs_zero_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="aletheia_model.pricing"):
        cost = PriceTable({}).cost("nope", Usage(input_tokens=10, output_tokens=10))
    assert cost == Decimal(0)
    assert "nope" in caplog.text


def test_FR_OBS_02_default_table_local_models_are_free() -> None:
    table = default_price_table()
    usage = Usage(input_tokens=10_000, output_tokens=10_000)
    for model_id in ("qwen2.5:7b-instruct", "bge-m3", "bge-reranker-v2-m3"):
        assert table.cost(model_id, usage) == Decimal(0)
    assert table.prices["mistral-small"].input_per_1k == Decimal("0.0001")
    assert table.prices["mistral-small"].output_per_1k == Decimal("0.0003")


def test_FR_OBS_02_from_mapping_accepts_floats_and_strings() -> None:
    table = PriceTable.from_mapping({"m": {"input_per_1k": 0.0001, "output_per_1k": "0.0003"}})
    assert table.prices["m"].input_per_1k == Decimal("0.0001")
    assert table.prices["m"].output_per_1k == Decimal("0.0003")


@pytest.mark.parametrize(
    "bad",
    [
        {"m": {"input_per_1k": 1}},  # missing output
        {"m": {"input_per_1k": "abc", "output_per_1k": 1}},  # not a number
        {"m": {"input_per_1k": None, "output_per_1k": 1}},
        {"m": {"input_per_1k": True, "output_per_1k": 1}},
    ],
)
def test_FR_OBS_02_from_mapping_rejects_bad_entries(bad: dict[str, dict[str, object]]) -> None:
    with pytest.raises(ValueError, match="invalid price entry"):
        PriceTable.from_mapping(bad)


def test_FR_OBS_02_negative_prices_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ModelPrice(input_per_1k=Decimal("-0.1"), output_per_1k=Decimal(0))
    with pytest.raises(ValueError, match="invalid price entry"):
        PriceTable.from_mapping({"m": {"input_per_1k": 0.1, "output_per_1k": -1}})
    path = tmp_path / "neg.yaml"
    path.write_text("m:\n  input_per_1k: -0.5\n  output_per_1k: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid price entry"):
        PriceTable.from_yaml(path)


def test_FR_OBS_02_from_yaml_flat_and_nested(tmp_path: Path) -> None:
    flat = tmp_path / "flat.yaml"
    flat.write_text("mistral-small:\n  input_per_1k: 0.0001\n  output_per_1k: 0.0003\n", encoding="utf-8")
    nested = tmp_path / "nested.yaml"
    nested.write_text("prices:\n  big:\n    input_per_1k: 1\n    output_per_1k: 2\n", encoding="utf-8")

    assert PriceTable.from_yaml(flat).prices["mistral-small"].output_per_1k == Decimal("0.0003")
    assert PriceTable.from_yaml(nested).cost("big", Usage(input_tokens=1000, output_tokens=1000)) == Decimal(
        3
    )


@pytest.mark.parametrize("content", ["- a\n- b\n", "m: 5\n", "prices: [1]\n"])
def test_FR_OBS_02_from_yaml_rejects_bad_shape(tmp_path: Path, content: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        PriceTable.from_yaml(path)
