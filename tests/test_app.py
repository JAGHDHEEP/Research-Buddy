"""Click through the real app, without a browser."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

MAIN = str(Path(__file__).parent.parent / "main.py")
REAL = "we use the BooksCorpus (800M words) (Zhu et al., 2015) and English Wikipedia"


@pytest.fixture
def app():
    app = AppTest.from_file(MAIN, default_timeout=30).run()
    assert not app.exception
    return app


@pytest.fixture
def upload(monkeypatch):
    """Pretend that the reader has added files."""

    def add(**files):
        added = [
            SimpleNamespace(
                name=name.replace("_", "."), file_id=name, getvalue=lambda text=text: text.encode()
            )
            for name, text in files.items()
        ]
        monkeypatch.setattr(streamlit, "file_uploader", lambda *args, **kwargs: added)

    return add


def button(app, label):
    return next(b for b in app.button if b.label.startswith(label))


def titles(app):
    return [item.value for item in app.main.header]


def words(app):
    return " ".join(item.proto.body for item in app.get("html"))


def ask(app, question):
    app.text_input(key="question").set_value(question)
    button(app, "Ask").click().run()
    assert not app.exception


def add_key(app):
    next(t for t in app.text_input if t.label == "API key").set_value("key").run()
    assert not app.exception


def test_opens_with_the_sample_paper_already_answered(app):
    assert titles(app) == ["Best matches in the paper", "Page 5 of 16"]
    assert "BooksCorpus (800M words)" in words(app)


def test_example_questions_and_page_buttons(app):
    button(app, "What learning rates").click().run()
    assert app.text_input(key="question").value.startswith("What learning rates")
    before = titles(app)[-1]
    button(app, "Show page").click().run()
    assert titles(app)[-1] != before


def test_turning_pages_and_jumping_to_a_section(app):
    button(app, "›").click().run()
    assert titles(app)[-1] == "Page 6 of 16"
    contents = app.selectbox(key="section")
    assert [option for option in contents.options if "References" in option] == [
        "p. 10  References"
    ]
    contents.select("p. 7  Ablation Studies").run()
    assert titles(app)[-1] == "Page 7 of 16"
    ask(app, "What does this paper propose?")
    assert titles(app)[-1] == "Page 1 of 16"  # a new question goes back to its own evidence


def test_warns_when_the_paper_does_not_mention_the_question(app):
    ask(app, "Do bananas ripen in Zanzibar?")
    assert "bananas, ripen, Zanzibar" in app.warning[0].value
    ask(app, "What does this paper propose?")
    assert not app.warning


def test_a_model_failure_is_shown_once_and_not_paid_for_twice(app, monkeypatch):
    calls = []

    def refuse(*args, **kwargs):
        calls.append(args)
        raise OSError("no network in tests")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    add_key(app)
    assert "Could not reach" in app.error[0].value
    assert "Best matches in the paper" in titles(app)
    button(app, "›").click().run()
    assert "Could not reach" in app.error[0].value
    assert len(calls) == 1
    button(app, "Try again").click().run()
    assert len(calls) == 2


def test_claims_are_checked_and_open_their_page(app, monkeypatch):
    reply = {
        "claims": [
            {"text": "It used BooksCorpus.", "passage": 1, "quote": REAL},
            {"text": "It is simple.", "passage": 1, "quote": "BERT is conceptually simple"},
            {"text": "It used tweets.", "passage": 1, "quote": "trained on five billion tweets"},
        ]
    }
    message = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode()

    class Response:
        read = staticmethod(lambda: message)
        __enter__ = lambda self: self  # noqa: E731
        __exit__ = lambda self, *args: None  # noqa: E731

    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Response())
    add_key(app)
    assert "Quote found. Page 5" in words(app)
    assert "The quote the model gave is not in the paper." in words(app)
    app.button(key="claim-1").click().run()
    assert titles(app)[-1] == "Page 1 of 16"


def test_own_files_get_a_question_that_fits(upload):
    upload(llamas_txt="Abstract\n\nWe propose to train llamas. They worked for <b>three</b> days.")
    app = AppTest.from_file(MAIN, default_timeout=30).run()
    assert not app.exception
    assert app.text_input(key="question").value == "What does this paper propose?"
    assert "Page" not in " ".join(titles(app))  # text files have no pages
    assert "&lt;b&gt;three" in words(app)


def test_comparing_papers(upload):
    upload(
        first_txt="Data\n\nWe trained the model on 42 llamas in Peru. The llamas were happy there.",
        second_txt="Data\n\nWe trained the model on 17 camels in Egypt. The camels were tired.",
        bad_pdf="this is not a PDF",
    )
    app = AppTest.from_file(MAIN, default_timeout=30).run()
    assert "bad.pdf is damaged" in app.error[0].value
    app.toggle[0].set_value(True).run()
    ask(app, "How many animals was the model trained on?")
    assert "42 llamas" in words(app)
    assert "17 camels" in words(app)


def test_two_files_with_the_same_name(monkeypatch):
    texts = [b"We counted 42 llamas in the field.", b"We counted 17 camels in the field."]
    same = [
        SimpleNamespace(name="a.txt", file_id=str(i), getvalue=lambda text=text: text)
        for i, text in enumerate(texts)
    ]
    monkeypatch.setattr(streamlit, "file_uploader", lambda *args, **kwargs: same)
    app = AppTest.from_file(MAIN, default_timeout=30).run()
    ask(app, "How many camels were counted?")
    assert "a (2).txt" in words(app)
