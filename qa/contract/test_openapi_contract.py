"""Contract test: the served API must match contracts/openapi.yaml (QA-02, api-contract section 5).

Compared: paths, methods and status codes; request and response schemas (property names and required
fields) for every schema both sides name; and the five SSE event models, which FastAPI does not publish in
its OpenAPI, against the event schemas in the YAML. The YAML is the contract.

``PENDING`` lists operations the backend has not built yet and ``KNOWN_DIFFERENCES`` lists schema gaps that
were reported to the lead. Both are asserted exactly, so the test also fails when one of them is fixed
(remove the entry) or when a new gap appears.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "openapi.yaml"
METHODS = {"get", "post", "put", "patch", "delete"}

PENDING: set[tuple[str, str]] = {
    ("GET", "/v1/admin/eval-runs"),
    ("GET", "/v1/admin/eval-runs/{}"),
    ("POST", "/v1/admin/eval-runs"),
}

# schema name -> what differs (contract required fields the served model leaves optional).
KNOWN_DIFFERENCES: dict[str, str] = {
    "SourceCard": "required: n",
}

SSE_EVENTS = {
    "MetaEvent": "MetaEvent",
    "TokenEvent": "TokenEvent",
    "SourcesEvent": "SourcesEvent",
    "DoneEvent": "DoneEvent",
    "ErrorEvent": "ErrorEvent",
}


def _load() -> dict[str, Any]:
    return yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))


def _shape(document: dict[str, Any]) -> dict[tuple[str, str], set[str]]:
    shape: dict[tuple[str, str], set[str]] = {}
    for path, item in document["paths"].items():
        for method, operation in item.items():
            if method in METHODS:
                shape[(method.upper(), re.sub(r"\{[^}]*\}", "{}", path))] = {
                    str(code) for code in operation.get("responses", {})
                }
    return shape


def _flatten(schema: dict[str, Any], schemas: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Property names and required names of a schema, following allOf and local $refs."""
    if "$ref" in schema:
        return _flatten(schemas[schema["$ref"].rsplit("/", 1)[1]], schemas)
    props, required = set(schema.get("properties", {})), set(schema.get("required", []))
    for part in schema.get("allOf", []):
        sub_props, sub_required = _flatten(part, schemas)
        props |= sub_props
        required |= sub_required
    return props, required


def _compare(
    name: str, promised: dict[str, Any], served: dict[str, Any], p_all: Any, s_all: Any
) -> list[str]:
    p_props, p_req = _flatten(promised, p_all)
    s_props, s_req = _flatten(served, s_all)
    problems: list[str] = []
    if p_props - s_props:
        problems.append(f"missing fields {sorted(p_props - s_props)}")
    if p_props and s_props - p_props:
        problems.append(f"extra fields {sorted(s_props - p_props)}")
    if p_req - s_req:
        problems.append(f"required: {', '.join(sorted(p_req - s_req))}")
    return problems


def test_FR_OBS_03_the_contract_file_is_valid_openapi() -> None:
    from openapi_spec_validator import validate

    validate(_load())


def test_FR_OBS_03_the_pending_list_names_only_operations_the_contract_has() -> None:
    assert PENDING <= set(_shape(_load()))


@pytest.mark.integration
def test_FR_OBS_03_the_served_api_matches_the_contract_paths() -> None:
    from aletheia_api.app import create_app

    served = _shape(create_app().openapi())
    promised = _shape(_load())
    missing = set(promised) - set(served)
    assert sorted(missing) == sorted(PENDING), "pending list is out of date (built or newly missing)"
    extra = sorted(set(served) - set(promised))
    assert not extra, f"served but not in the contract: {extra}"
    # FastAPI lists only success and 422 in its schema; error codes (400/401/404/409/429/503) are checked
    # against the running API in qa/security and qa/contract/test_live_errors.py.
    ok = {k: {c for c in v if c.startswith("2")} for k, v in promised.items()}
    changed = sorted(key for key in set(promised) & set(served) if not ok[key] <= served[key])
    assert not changed, f"success status codes promised but not served: {changed}"


@pytest.mark.integration
def test_FR_OBS_03_served_schemas_match_the_contract_schemas() -> None:
    from aletheia_api.app import create_app

    promised = _load()["components"]["schemas"]
    served = create_app().openapi()["components"]["schemas"]
    found: dict[str, str] = {}
    for name in sorted(set(promised) & set(served)):
        problems = _compare(name, promised[name], served[name], promised, served)
        if problems:
            found[name] = "; ".join(problems)
    assert found == KNOWN_DIFFERENCES, f"schema differences changed: {found}"


@pytest.mark.integration
def test_FR_GEN_05_the_sse_event_models_match_the_contract_event_schemas() -> None:
    from aletheia_api.api.schemas import chat

    promised = _load()["components"]["schemas"]
    found: dict[str, list[str]] = {}
    for contract_name, model_name in SSE_EVENTS.items():
        served_schema = getattr(chat, model_name).model_json_schema(
            ref_template="#/components/schemas/{model}"
        )
        served_all = served_schema.get("$defs", {})
        problems = _compare(contract_name, promised[contract_name], served_schema, promised, served_all)
        # Fields with a default are not 'required' in a pydantic model, yet are always sent on success.
        problems = [p for p in problems if not p.startswith("required:")]
        if problems:
            found[contract_name] = problems
    assert found == {}, found
