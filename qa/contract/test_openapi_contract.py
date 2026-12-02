"""Contract test: the served API must match contracts/openapi.yaml (QA-02, api-contract section 5).

Compared: paths, methods and response status codes. The YAML is the contract, so anything the backend adds or
leaves out is reported.
"""

from pathlib import Path

import pytest
import yaml

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "openapi.yaml"
METHODS = {"get", "post", "put", "patch", "delete"}


def _shape(document: dict) -> dict[tuple[str, str], set[str]]:
    shape: dict[tuple[str, str], set[str]] = {}
    for path, item in document["paths"].items():
        for method, operation in item.items():
            if method in METHODS:
                shape[(method.upper(), path)] = {str(code) for code in operation.get("responses", {})}
    return shape


def test_FR_OBS_03_the_contract_file_is_valid_openapi() -> None:
    from openapi_spec_validator import validate

    validate(yaml.safe_load(CONTRACT.read_text(encoding="utf-8")))


@pytest.mark.integration
def test_FR_OBS_03_the_served_api_matches_the_contract() -> None:
    from aletheia_api.app import create_app

    served = _shape(create_app().openapi())
    promised = _shape(yaml.safe_load(CONTRACT.read_text(encoding="utf-8")))
    missing = sorted(set(promised) - set(served))
    extra = sorted(set(served) - set(promised))
    changed = sorted(key for key in set(promised) & set(served) if not promised[key] <= served[key])
    assert not missing, f"in the contract but not served: {missing}"
    assert not extra, f"served but not in the contract: {extra}"
    assert not changed, f"status codes promised but not served: {changed}"
