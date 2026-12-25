"""Open the page that GitHub Pages serves, in a real browser.

This is slow and needs the internet, so it only runs where Playwright is installed:

    pip install playwright && playwright install chromium
"""

import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).parent.parent
START = 120_000  # milliseconds to download Python and start the app


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=ROOT))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture
def page():
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch()
        yield browser.new_page()
        browser.close()


def test_the_app_starts_and_answers(url, page):
    page.goto(url)
    page.get_by_text("BooksCorpus (800M words)").wait_for(timeout=START)
    assert page.locator("#loading").count() == 0
    page.get_by_role("button", name="What does this paper propose?").click()
    page.get_by_text("We introduce a new language representation model").wait_for()
    assert page.get_by_text("Traceback").count() == 0


def test_a_failed_start_is_reported(url, page):
    """The loading screen used to stay up forever."""
    page.route("**/research_buddy/search.py", lambda route: route.abort())
    page.goto(url)
    page.get_by_text("could not start").wait_for(timeout=START)
    assert page.get_by_role("button", name="Reload").is_visible()
