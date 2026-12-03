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
# A throwaway admin for the test API instance (QA .env, never the real admin; see qa/TEST_PLAN.md).
ADMIN_USER = os.environ.get("E2E_ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("E2E_ADMIN_PASSWORD")
needs_admin = pytest.mark.skipif(not ADMIN_PASSWORD, reason="set E2E_ADMIN_PASSWORD (throwaway API admin)")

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


def _sign_in(page: object) -> None:
    page.goto(f"{E2E_URL}/login")  # type: ignore[attr-defined]
    page.get_by_label("Username").fill(ADMIN_USER)  # type: ignore[attr-defined]
    page.get_by_label("Password").fill(ADMIN_PASSWORD or "")  # type: ignore[attr-defined]
    page.get_by_role("button", name="Sign in").click()  # type: ignore[attr-defined]
    page.wait_for_url("**/admin")  # type: ignore[attr-defined]


def test_FR_UI_filters_a_make_chosen_in_the_filter_menu_is_sent_with_the_question_and_can_be_cleared(
    page: object,
) -> None:
    page.goto(f"{E2E_URL}/chat")  # type: ignore[attr-defined]
    page.get_by_role("button", name="Filter", exact=True).click()  # type: ignore[attr-defined]
    page.get_by_label("Make", exact=True).fill("ford")  # type: ignore[attr-defined]
    page.get_by_role("option", name="FORD").first.click()  # type: ignore[attr-defined]
    page.keyboard.press("Escape")  # type: ignore[attr-defined]
    page.get_by_text("FORD", exact=False).first.wait_for()  # type: ignore[attr-defined]
    box = page.locator("textarea")  # type: ignore[attr-defined]
    box.fill(ANSWER_Q)
    with page.expect_request("**/v1/chat") as request_info:  # type: ignore[attr-defined]
        box.press("Enter")
    sent = request_info.value.post_data_json
    assert sent["filters"]["make"].upper() == "FORD"
    page.get_by_text("Sources · 1").wait_for()  # type: ignore[attr-defined]
    page.get_by_role("button", name="Clear filters: FORD").first.click()  # type: ignore[attr-defined]
    assert page.get_by_role("button", name="Clear filters: FORD").count() == 0  # type: ignore[attr-defined]


def test_FR_FB_a_thumbs_up_is_accepted(page: object) -> None:
    _ask(page, ANSWER_Q)
    page.get_by_text("Sources · 1").wait_for()  # type: ignore[attr-defined]
    page.get_by_role("button", name="Helpful", exact=True).click()  # type: ignore[attr-defined]
    page.get_by_text("Thanks for the feedback").wait_for()  # type: ignore[attr-defined]


def test_FR_FB_a_thumbs_down_asks_for_reasons_and_is_accepted(page: object) -> None:
    _ask(page, ANSWER_Q)
    page.get_by_text("Sources · 1").wait_for()  # type: ignore[attr-defined]
    page.get_by_role("button", name="Not helpful", exact=True).click()  # type: ignore[attr-defined]
    page.get_by_text("What was wrong?").wait_for()  # type: ignore[attr-defined]
    page.get_by_text("Missing information").click()  # type: ignore[attr-defined]
    # the reasons form comes before the composer in the page; the composer's own Send is disabled when empty
    page.get_by_role("button", name="Send", exact=True).first.click()  # type: ignore[attr-defined]
    page.get_by_text("Thanks for the feedback").wait_for()  # type: ignore[attr-defined]


def test_FR_UI_record_view_shows_a_recall_with_defect_and_remedy_and_a_missing_record_says_so(
    page: object,
) -> None:
    page.goto(f"{E2E_URL}/records/recall%3A21V805000")  # type: ignore[attr-defined]
    page.get_by_text("DEFECT SUMMARY").wait_for()  # type: ignore[attr-defined]
    text = page.locator("body").inner_text()  # type: ignore[attr-defined]
    assert "21V805000" in text and "REMEDY" in text
    page.goto(f"{E2E_URL}/records/recall%3A00V000000")  # type: ignore[attr-defined]
    page.get_by_text("This record could not be found.").wait_for()  # type: ignore[attr-defined]


def test_FR_UI_a_source_card_in_the_panel_opens_the_record_view(page: object) -> None:
    _ask(page, ANSWER_Q)
    page.get_by_text("Sources · 1").wait_for()  # type: ignore[attr-defined]
    page.locator("[data-source-n='1']").first.click()  # type: ignore[attr-defined]
    page.get_by_text("DEFECT SUMMARY").wait_for()  # type: ignore[attr-defined]


def test_NFR_PRIV_history_a_conversation_can_be_deleted_from_the_list(page: object) -> None:
    _ask(page, "Hello!")
    page.get_by_text("Instant reply").wait_for()  # type: ignore[attr-defined]
    assert page.get_by_text("No conversations yet").count() == 0  # type: ignore[attr-defined]
    page.get_by_role("button", name="Delete conversation").first.click(force=True)  # type: ignore[attr-defined]
    page.get_by_text("No conversations yet").wait_for()  # type: ignore[attr-defined]


@needs_admin
def test_FR_ADM_01_a_wrong_password_is_refused_and_the_right_one_opens_the_admin_area(page: object) -> None:
    page.goto(f"{E2E_URL}/login")  # type: ignore[attr-defined]
    page.get_by_label("Username").fill(ADMIN_USER)  # type: ignore[attr-defined]
    page.get_by_label("Password").fill("not-the-password")  # type: ignore[attr-defined]
    page.get_by_role("button", name="Sign in").click()  # type: ignore[attr-defined]
    page.get_by_text("Username or password is not correct.").wait_for()  # type: ignore[attr-defined]
    _sign_in(page)
    page.get_by_role("heading", name="Ingestion").first.wait_for()  # type: ignore[attr-defined]


@needs_admin
@pytest.mark.parametrize(
    ("path", "heading"),
    [
        pytest.param(
            "/admin",
            "Ingestion",
            marks=pytest.mark.xfail(
                strict=True,
                reason="serious aria-hidden-focus: the donut chart wraps a focusable recharts svg in "
                "aria-hidden (frontend charts component: set accessibilityLayer={false} on PieChart); "
                "remove this mark when fixed",
            ),
        ),
        ("/admin/configs", "Configs"),
        ("/admin/eval", "Evaluation"),
        ("/admin/feedback", "Feedback"),
        ("/admin/costs", "Cost"),
    ],
)
def test_FR_ADM_admin_pages_render_for_a_signed_in_admin_and_have_no_serious_axe_findings(
    page: object, path: str, heading: str
) -> None:
    _sign_in(page)
    page.goto(f"{E2E_URL}{path}")  # type: ignore[attr-defined]
    page.get_by_role("heading", name=heading).first.wait_for()  # type: ignore[attr-defined]
    page.wait_for_load_state("networkidle")  # type: ignore[attr-defined]
    assert _axe_violations(page) == []


@needs_admin
def test_FR_ADM_01_signing_out_returns_to_the_login_page(page: object) -> None:
    _sign_in(page)
    page.get_by_role("button", name="Sign out").click()  # type: ignore[attr-defined]
    page.goto(f"{E2E_URL}/admin")  # type: ignore[attr-defined]
    page.wait_for_url("**/login")  # type: ignore[attr-defined]
