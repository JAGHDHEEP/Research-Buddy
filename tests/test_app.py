"""Click through the real app, without a browser."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import research_buddy.answer as answer

MAIN = str(Path(__file__).parent.parent / "main.py")


@pytest.fixture
def app():
    app = AppTest.from_file(MAIN, default_timeout=30).run()
    assert not app.exception
    return app


def button(app, label):
    return next(b for b in app.button if b.label.startswith(label))


def titles(app):
    return [item.value for item in app.subheader]


def test_opens_with_the_sample_paper_already_answered(app):
    assert titles(app) == ["Best matches in the paper", "Page 5 of 16"]


def test_example_questions_and_page_buttons(app):
    button(app, "What does this paper propose?").click().run()
    assert app.text_input(key="question").value == "What does this paper propose?"
    before = titles(app)[-1]
    button(app, "Show page").click().run()
    assert not app.exception
    assert titles(app)[-1] != before


def test_warns_when_the_paper_does_not_mention_the_question(app):
    app.text_input(key="question").set_value("Do bananas ripen in Zanzibar?")
    button(app, "Ask").click().run()
    assert "bananas, ripen, Zanzibar" in app.warning[0].value


def test_a_model_failure_still_leaves_the_search_results(app, monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in tests")

    monkeypatch.setattr(answer.urllib.request, "urlopen", refuse)
    next(t for t in app.text_input if t.label == "API key").set_value("key").run()
    assert "Could not get an answer" in app.error[0].value
    assert "Best matches in the paper" in titles(app)
