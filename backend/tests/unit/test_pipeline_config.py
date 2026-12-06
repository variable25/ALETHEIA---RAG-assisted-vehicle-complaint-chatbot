"""Pipeline config loader (FR-ADM-03 AC 2, FR-GEN-07)."""

from __future__ import annotations

from pathlib import Path

import pytest
from aletheia_api.platform.pipeline_config import ConfigError, load_pipeline_config

CONFIGS = Path(__file__).resolve().parents[3] / "model" / "configs"


@pytest.mark.parametrize("config_id", ["hybrid-rerank.v1", "hybrid.v1"])
def test_FR_ADM_03_shipped_configs_load_with_prompt_versions(config_id: str) -> None:
    config = load_pipeline_config(config_id, CONFIGS)
    assert config.id == config_id
    assert config.prompt_versions["answer"] == "v1"
    assert config.retrieval.rerank_candidates == 30
    assert config.max_answer_tokens == 600


def test_FR_ADM_03_reranker_switch_differs_between_the_two_files() -> None:
    assert load_pipeline_config("hybrid-rerank.v1", CONFIGS).retrieval.reranker_on is True
    assert load_pipeline_config("hybrid.v1", CONFIGS).retrieval.reranker_on is False


def write(tmp_path: Path, body: str) -> None:
    (tmp_path / "bad.v1.yaml").write_text(body, encoding="utf-8")


def test_FR_ADM_03_missing_file_names_the_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"nope\.v1\.yaml"):
        load_pipeline_config("nope.v1", tmp_path)


def test_FR_ADM_03_invalid_value_names_file_and_field(tmp_path: Path) -> None:
    write(tmp_path, "name: bad\nversion: 1\nprompt_versions: {answer: v1}\nrerank_top_n: 99\n")
    with pytest.raises(ConfigError, match=r"bad\.v1\.yaml.*rerank_top_n"):
        load_pipeline_config("bad.v1", tmp_path)


def test_FR_ADM_03_missing_required_field_names_the_field(tmp_path: Path) -> None:
    write(tmp_path, "name: bad\nversion: 1\n")
    with pytest.raises(ConfigError, match=r"prompt_versions"):
        load_pipeline_config("bad.v1", tmp_path)


@pytest.mark.parametrize("body", ["- a\n- b\n", "key: [unclosed\n", ""])
def test_FR_ADM_03_not_a_mapping_or_not_yaml_is_a_config_error(tmp_path: Path, body: str) -> None:
    write(tmp_path, body)
    with pytest.raises(ConfigError, match=r"bad\.v1\.yaml"):
        load_pipeline_config("bad.v1", tmp_path)


def test_FR_ADM_03_deploy_config_is_v6_without_the_reranker() -> None:
    deploy = load_pipeline_config("hybrid.v2", CONFIGS)
    base = load_pipeline_config("hybrid-rerank.v6", CONFIGS)
    assert deploy.id == "hybrid.v2"
    assert deploy.retrieval.reranker_on is False
    assert deploy.retrieval.similarity_threshold == 0.40
    assert deploy.prompt_versions == base.prompt_versions
    same = base.retrieval.model_copy(update={"reranker_on": False})
    assert deploy.retrieval == same


def test_FR_ADM_03_deploy_config_v3_only_raises_the_similarity_threshold() -> None:
    v2 = load_pipeline_config("hybrid.v2", CONFIGS)
    v3 = load_pipeline_config("hybrid.v3", CONFIGS)
    assert v3.id == "hybrid.v3"
    assert v3.retrieval.reranker_on is False
    assert v3.retrieval.similarity_threshold == 0.55
    assert v3.retrieval.answer_sources == 4
    assert v3.retrieval == v2.retrieval.model_copy(update={"similarity_threshold": 0.55})
    assert v3.prompt_versions == v2.prompt_versions


def test_FR_RET_05_deploy_config_v4_only_switches_to_the_topic_judging_rewrite_prompt() -> None:
    v3 = load_pipeline_config("hybrid.v3", CONFIGS)
    v4 = load_pipeline_config("hybrid.v4", CONFIGS)
    assert v4.id == "hybrid.v4"
    assert v4.retrieval == v3.retrieval
    assert v4.prompt_versions == {**v3.prompt_versions, "rewrite": "v3"}
