"""Use the page that GitHub Pages serves, in a real browser, the way a reader would.

This is slow and needs the internet, so it only runs where Playwright is installed:

    pip install playwright && playwright install chromium
    pytest tests/test_hosted_page.py

Set BROWSER to firefox or webkit (the engine of Safari) to try another browser.
"""

import json
import os
import re
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect
ROOT = Path(__file__).parent.parent
START = 180_000  # milliseconds to download Python and start the app
expect.set_options(timeout=30_000)


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=ROOT))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as driver:
        browser = getattr(driver, os.environ.get("BROWSER", "chromium")).launch()
        yield browser
        browser.close()


@pytest.fixture(scope="module")
def app(url, browser):
    """The app, started once, because that takes a while. The tests below share it."""
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    page.goto(url)
    page.get_by_text("BooksCorpus (800M words)").wait_for(timeout=START)
    yield page
    page.close()


def heading(app, text):
    return app.get_by_role("heading", name=text)


def ask(app, question):
    box = app.get_by_label("Your question")
    box.fill(question)
    box.press("Enter")


def upload(app, *files):
    app.locator("input[type=file]").set_input_files(
        [{"name": name, "mimeType": "text/plain", "buffer": data} for name, data in files]
    )


def test_opens_with_an_answer(app):
    expect(app.locator("#loading")).to_have_count(0)
    expect(heading(app, "Page 5 of 16")).to_be_visible()
    expect(app.get_by_alt_text(re.compile("Page 5 of BERT.*highlighted"))).to_be_visible()


def test_examples_and_pages(app):
    app.get_by_role("button", name="What does this paper propose?").click()
    expect(app.get_by_text("We introduce a new language representation model")).to_be_visible()
    expect(heading(app, "Page 1 of 16")).to_be_visible()
    app.get_by_role("button", name="›").click()
    expect(heading(app, "Page 2 of 16")).to_be_visible()
    app.get_by_role("combobox", name="Contents").fill("Ablation")
    app.get_by_role("option", name="Ablation Studies").first.click()
    expect(heading(app, "Page 7 of 16")).to_be_visible()


def test_a_question_the_paper_does_not_answer(app):
    ask(app, "Do bananas ripen in Zanzibar?")
    expect(app.get_by_text("Not found in the text: bananas, ripen, Zanzibar")).to_be_visible()


def test_an_answer_from_a_language_model_is_checked(app):
    def reply(text, quote):
        return {"text": text, "passage": 1, "quote": quote}

    claims = [
        reply("It used books.", "we use the BooksCorpus (800M words)"),
        reply("It used tweets.", "we also include five billion tweets"),
        reply("The books have 900M words.", "we use the BooksCorpus (800M words)"),
    ]
    sent = []

    def answer(route):
        headers = {"access-control-allow-origin": "*", "access-control-allow-headers": "*"}
        if route.request.method == "OPTIONS":
            # A star does not cover this header, so it has to be named.
            headers["access-control-allow-headers"] = "authorization, content-type, user-agent"
            route.fulfill(status=204, headers=headers)
            return
        sent.append(route.request)
        message = {"message": {"content": json.dumps({"claims": claims})}}
        route.fulfill(status=200, headers=headers, body=json.dumps({"choices": [message]}))

    app.context.route("https://api.groq.com/**", answer)
    key = app.get_by_role("textbox", name="API key")
    key.fill("test-key")
    key.press("Enter")
    ask(app, "Which corpus was used for pre-training?")
    expect(app.get_by_text("Quote found. Page 5")).to_be_visible()
    expect(app.get_by_text("The quote the model gave is not in the paper.")).to_be_visible()
    expect(app.get_by_text("This number is not near the quote: 900.")).to_be_visible()
    assert sent[-1].headers["authorization"] == "Bearer test-key"
    calls = len(sent)
    app.get_by_role("button", name="›").click()
    expect(heading(app, "Page 6 of 16")).to_be_visible()
    assert len(sent) == calls  # turning a page does not cost another request
    key.fill("")
    key.press("Enter")
    expect(app.get_by_role("heading", name="Answer", exact=True)).to_have_count(0)


def test_own_files(app):
    upload(
        app,
        ("llamas.txt", b"Data\n\nWe trained the model on 42 <b>llamas</b> in Peru for a year."),
        ("camels.txt", b"Data\n\nWe trained the model on 17 camels in Egypt for a year."),
        ("broken.pdf", b"this is not a PDF"),
    )
    expect(app.get_by_text("broken.pdf is damaged or password protected.")).to_be_visible()
    app.get_by_text("Compare: show the best sentence from each paper").click()
    ask(app, "How many animals was the model trained on?")
    expect(app.get_by_text("on 42 <b>llamas</b> in Peru").first).to_be_visible()
    expect(app.get_by_text("on 17 camels in Egypt").first).to_be_visible()


def test_fits_on_a_phone(app):
    app.set_viewport_size({"width": 390, "height": 844})
    assert app.evaluate("document.documentElement.scrollWidth - innerWidth") <= 0


def test_a_failed_start_is_reported(url, browser):
    """The loading screen used to stay up forever."""
    page = browser.new_page()
    page.route("**/research_buddy/search.py", lambda route: route.abort())
    page.goto(url)
    page.get_by_text("could not start").wait_for(timeout=START)
    assert page.get_by_role("button", name="Reload").is_visible()
    page.close()
