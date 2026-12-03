"""QA-12: axe-core on the pages that render without the API (NFR-USE-02: zero serious or critical findings).

The CI frontend job builds and starts the frontend with no API and runs this file with ``E2E_URL`` and
``AXE_PATH`` set. The full checks with live answers (answer, panel, refusal) stay in ``test_ui_e2e.py``.
Skipped when ``E2E_URL`` is unset.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

E2E_URL = os.environ.get("E2E_URL")
AXE_PATH = os.environ.get("AXE_PATH")

pytestmark = pytest.mark.skipif(not E2E_URL, reason="set E2E_URL to the running frontend")

# Pages that need no API to render. /chat is the empty conversation, /login the admin login form.
PAGES = ["/chat", "/login", "/privacy"]


@pytest.fixture(scope="module")
def browser() -> Iterator[object]:
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        instance = p.chromium.launch()
        yield instance
        instance.close()


@pytest.mark.parametrize("viewport", [(1280, 800), (375, 812)], ids=["desktop", "mobile"])
@pytest.mark.parametrize("path", PAGES)
def test_NFR_USE_02_axe_finds_no_serious_or_critical_violations_without_the_api(
    browser: object, path: str, viewport: tuple[int, int]
) -> None:
    assert AXE_PATH and Path(AXE_PATH).exists(), "set AXE_PATH to axe-core's axe.min.js"
    context = browser.new_context(viewport={"width": viewport[0], "height": viewport[1]})  # type: ignore[attr-defined]
    page = context.new_page()
    page.goto(f"{E2E_URL}{path}")
    page.wait_for_load_state("networkidle")
    page.add_script_tag(path=AXE_PATH)
    found = page.evaluate("axe.run(document).then(r => r.violations.map(v => v.impact + ' ' + v.id))")
    context.close()
    blocking = [v for v in found if v.split()[0] in ("serious", "critical")]
    assert blocking == [], f"{path} at {viewport}: {blocking}"
