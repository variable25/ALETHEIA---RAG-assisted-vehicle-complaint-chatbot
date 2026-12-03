"""QA-11 / QA-12: browser end-to-end tests (FR-UI-01..11, UC-01..UC-06) and axe-core (NFR-USE-02).

Needs a running API, the frontend, and Playwright with Chromium. Nothing is installed by the project; run with
``uv run --with playwright==1.49.1 python -m playwright install chromium`` once, then::

    E2E_URL=http://localhost:3000 AXE_PATH=<frontend>/node_modules/axe-core/axe.min.js \
      uv run --package aletheia-qa --with playwright==1.49.1 python -m pytest qa/e2e -m integration

The tests write conversations to the API's database: point the API at a throwaway database (see TEST_PLAN.md).
"""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

E2E_URL = os.environ.get("E2E_URL")
AXE_PATH = os.environ.get("AXE_PATH")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not E2E_URL, reason="set E2E_URL to the running frontend"),
]

ANSWER_Q = "Which recall covers airbag problems on the Ford F-150 2021?"
DE_Q = "Welche Rückrufe gibt es für den Ford F-150 2021 wegen der Airbags?"
OUT_OF_SCOPE_Q = "What is the best pizza topping?"
XSS_Q = '<img src=x onerror="window.__xss=1"><script>window.__xss=2</script> ' + ANSWER_Q


@pytest.fixture(scope="module")
def browser() -> Iterator[object]:
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        instance = p.chromium.launch()
        yield instance
        instance.close()


@pytest.fixture
def page(browser: object) -> Iterator[object]:
    context = browser.new_context(viewport={"width": 1280, "height": 800})  # type: ignore[attr-defined]
    opened = context.new_page()
    opened.set_default_timeout(90_000)
    yield opened
    context.close()


def _ask(page: object, question: str) -> None:
    page.goto(f"{E2E_URL}/chat")  # type: ignore[attr-defined]
    box = page.locator("textarea")  # type: ignore[attr-defined]
    box.fill(question)
    box.press("Enter")


def _axe_violations(page: object) -> list[str]:
    assert AXE_PATH and Path(AXE_PATH).exists(), (
        "set AXE_PATH to axe-core's axe.min.js (frontend node_modules)"
    )
    page.add_script_tag(path=AXE_PATH)  # type: ignore[attr-defined]
    found = page.evaluate("axe.run(document).then(r => r.violations.map(v => v.impact + ' ' + v.id))")  # type: ignore[attr-defined]
    return [
        v for v in found if v.split()[0] in ("serious", "critical")
    ]  # NFR-USE-02: zero serious or critical


def test_FR_UI_01_an_english_question_gets_a_cited_answer_and_the_sources_panel_opens(page: object) -> None:
    _ask(page, ANSWER_Q)
    page.get_by_text("Sources · 1").wait_for()  # type: ignore[attr-defined]
    assert page.get_by_text("21V805000").first.is_visible()  # type: ignore[attr-defined]


def test_FR_LANG_03_a_german_question_gets_a_german_answer_with_a_citation(page: object) -> None:
    _ask(page, DE_Q)
    page.get_by_text("Sources · 1").wait_for()  # type: ignore[attr-defined]
    text = page.locator("main").inner_text()  # type: ignore[attr-defined]
    assert "betrifft" in text or "Rückruf" in text
    assert "21V805000" in text


def test_FR_GEN_05_an_out_of_scope_question_is_refused_and_the_panel_says_no_sources(page: object) -> None:
    _ask(page, OUT_OF_SCOPE_Q)
    page.get_by_text("No supporting sources found").first.wait_for()  # type: ignore[attr-defined]
    assert "I can't answer that from the data" in page.locator("main").inner_text()  # type: ignore[attr-defined]


def test_FR_GEN_09_small_talk_gets_the_template_reply_and_the_panel_stays_closed(page: object) -> None:
    _ask(page, "Hello!")
    page.get_by_text("Instant reply").wait_for()  # type: ignore[attr-defined]
    assert page.get_by_role("dialog").count() == 0  # type: ignore[attr-defined]


def test_NFR_SEC_04_html_in_a_question_is_shown_as_text_and_never_runs(page: object) -> None:
    _ask(page, XSS_Q)
    page.get_by_text("Sources · 1").wait_for()  # type: ignore[attr-defined]
    assert page.evaluate("window.__xss") is None  # type: ignore[attr-defined]
    assert page.locator("main img[src='x']").count() == 0  # type: ignore[attr-defined]
    assert page.locator("main script").count() == 0  # type: ignore[attr-defined]
    assert "<script>" in page.locator("main").inner_text()  # type: ignore[attr-defined]


def test_FR_LANG_01_the_language_switch_changes_the_interface(page: object) -> None:
    page.goto(f"{E2E_URL}/chat")  # type: ignore[attr-defined]
    page.get_by_role("button", name="DE", exact=True).click()  # type: ignore[attr-defined]
    page.wait_for_function("document.documentElement.lang === 'de'")  # type: ignore[attr-defined]


def test_NFR_SEC_07_the_admin_area_redirects_to_login_without_a_session(page: object) -> None:
    page.goto(f"{E2E_URL}/admin")  # type: ignore[attr-defined]
    page.wait_for_url("**/login")  # type: ignore[attr-defined]


def test_NFR_USE_02_mobile_has_no_horizontal_scroll(browser: object) -> None:
    context = browser.new_context(viewport={"width": 375, "height": 812})  # type: ignore[attr-defined]
    page = context.new_page()
    page.goto(f"{E2E_URL}/chat")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    context.close()


@pytest.mark.parametrize("path", ["/chat", "/privacy", "/login"])
def test_NFR_USE_02_axe_finds_no_violations_on_static_screens(page: object, path: str) -> None:
    page.goto(f"{E2E_URL}{path}")  # type: ignore[attr-defined]
    assert _axe_violations(page) == []


def test_NFR_USE_02_axe_finds_no_violations_on_an_answer_with_the_sources_panel(page: object) -> None:
    _ask(page, ANSWER_Q)
    page.get_by_text("Sources · 1").wait_for()  # type: ignore[attr-defined]
    assert _axe_violations(page) == []


def test_NFR_USE_02_axe_finds_no_violations_on_a_refusal(page: object) -> None:
    _ask(page, OUT_OF_SCOPE_Q)
    page.get_by_text("No supporting sources found").first.wait_for()  # type: ignore[attr-defined]
    assert _axe_violations(page) == []
