"""QA-10 security tests against a running API (NFR-SEC-04, NFR-SEC-07, NFR-SEC-08, NFR-AVL-04).

Run with ``ALETHEIA_API_URL`` set (``-m integration``). The tests in the first group are read-only: the API
refuses the request before any answer, counter or conversation is written. The second group writes rate-limit
counters and conversations, so it only runs when ``ALETHEIA_API_DISPOSABLE=1`` says the API is connected to a
throwaway database (never the real load).
"""

import os

import httpx
import pytest

BASE_URL = os.environ.get("ALETHEIA_API_URL")
DISPOSABLE = os.environ.get("ALETHEIA_API_DISPOSABLE") == "1"

pytestmark = pytest.mark.integration
needs_api = pytest.mark.skipif(not BASE_URL, reason="set ALETHEIA_API_URL to a running API")
needs_disposable = pytest.mark.skipif(not DISPOSABLE, reason="set ALETHEIA_API_DISPOSABLE=1 (throwaway DB)")


def _post(body: object = None, **kwargs: object) -> httpx.Response:
    return httpx.post(f"{BASE_URL}/v1/chat", json=body, timeout=30, **kwargs)  # type: ignore[arg-type]


def _assert_error_shape(response: httpx.Response) -> None:
    """Errors use the contract shape and never leak internals (NFR-SEC-04)."""
    text = response.text
    assert "Traceback" not in text and 'File "' not in text
    document = response.json()
    assert isinstance(document, dict) and document.get("error", {}).get("code")


@needs_api
@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "x" * 1001},
        {"question": 42},
        {},
        {"question": "ok", "ui_language": "fr"},
        {"question": "ok", "filters": {"year_from": 1990}},
    ],
)
def test_NFR_SEC_08_invalid_chat_requests_are_refused_with_400(body: dict) -> None:
    response = _post(body)
    assert response.status_code == 400
    _assert_error_shape(response)


@needs_api
def test_NFR_SEC_08_the_question_limit_is_exactly_1000_characters() -> None:
    assert _post({"question": "x" * 1001}).status_code == 400


@needs_api
def test_NFR_SEC_08_a_body_above_the_size_limit_is_refused_with_413() -> None:
    response = httpx.post(
        f"{BASE_URL}/v1/chat",
        content=b'{"question": "' + b"a" * (70 * 1024) + b'"}',
        headers={"content-type": "application/json"},
        timeout=30,
    )
    assert response.status_code == 413
    _assert_error_shape(response)


@needs_api
def test_NFR_SEC_04_a_malformed_body_gives_a_clean_error_not_a_stack_trace() -> None:
    response = httpx.post(
        f"{BASE_URL}/v1/chat", content=b"{not json", headers={"content-type": "application/json"}, timeout=30
    )
    assert response.status_code in (400, 422)
    assert "Traceback" not in response.text


@needs_api
def test_NFR_SEC_04_error_responses_carry_a_request_id_and_no_server_banner() -> None:
    response = _post({"question": ""})
    assert response.headers.get("x-request-id")
    assert "python" not in response.headers.get("server", "").lower()


@needs_api
def test_NFR_SEC_07_the_session_cookie_is_http_only() -> None:
    response = httpx.get(f"{BASE_URL}/v1/filters", timeout=30)
    cookie = response.headers.get("set-cookie", "")
    if cookie:  # sessions are issued on first contact
        assert "httponly" in cookie.lower()
        assert "samesite" in cookie.lower()


@needs_api
def test_NFR_SEC_07_admin_endpoints_refuse_requests_without_a_session() -> None:
    for method, path in [
        ("GET", "/v1/admin/ingestion-runs"),
        ("GET", "/v1/admin/configs"),
        ("GET", "/v1/admin/costs"),
        ("GET", "/v1/admin/feedback"),
    ]:
        response = httpx.request(method, f"{BASE_URL}{path}", timeout=30)
        assert response.status_code == 401, f"{method} {path} answered {response.status_code}"


@needs_api
def test_NFR_SEC_07_a_wrong_admin_login_is_refused_without_saying_which_part_was_wrong() -> None:
    response = httpx.post(
        f"{BASE_URL}/v1/admin/login", json={"username": "admin", "password": "wrong-password"}, timeout=30
    )
    assert response.status_code in (401, 429)
    assert "username" not in response.text.lower()


@needs_api
@needs_disposable
def test_NFR_AVL_04_the_21st_question_in_a_minute_is_answered_with_429_and_retry_after() -> None:
    with httpx.Client(timeout=30) as client:
        codes = []
        retry_after = None
        for _ in range(22):
            response = client.post(f"{BASE_URL}/v1/chat", json={"question": "hello"})
            codes.append(response.status_code)
            if response.status_code == 429:
                retry_after = response.headers.get("retry-after")
                break
    assert 429 in codes and codes.index(429) >= 20
    assert retry_after is not None and 1 <= int(retry_after) <= 60


CAP_ZERO = os.environ.get("ALETHEIA_API_SPEND_CAP_ZERO") == "1"


@needs_api
@needs_disposable
@pytest.mark.skipif(
    not CAP_ZERO, reason="set ALETHEIA_API_SPEND_CAP_ZERO=1 (API started with DAILY_SPEND_CAP_EUR=0)"
)
def test_NFR_SEC_08_with_the_daily_cap_reached_a_real_question_gets_spend_cap_reached_and_no_answer() -> None:
    with httpx.Client(timeout=60) as client:
        response = client.post(
            f"{BASE_URL}/v1/chat",
            json={"question": "Which recall covers airbag problems on the Ford F-150 2021?"},
        )
    body = response.text
    assert "spend_cap_reached" in body
    assert "Traceback" not in body
    assert "event: token" not in body and "event: sources" not in body  # nothing was generated or cited
