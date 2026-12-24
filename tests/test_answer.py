import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from research_buddy.answer import (
    PROVIDERS,
    ModelError,
    ask_model,
    check_claim,
    read_reply,
    to_markdown,
)
from research_buddy.search import best_quotes


@pytest.fixture(scope="module")
def hits(index):
    return index.search("Which corpus was used for pre-training?")


REAL = "we use the BooksCorpus (800M words) (Zhu et al., 2015) and English Wikipedia"


def test_a_real_quote_is_found_even_with_the_wrong_passage_number(hits):
    for number in (1, 5, 99, "two", None):
        claim = check_claim("It used BooksCorpus.", number, REAL, hits)
        assert claim.problem == ""
        assert claim.quote.text == REAL
        assert claim.quote.passage.page == 5


def test_case_spacing_and_punctuation_do_not_matter(hits):
    messy = "We use the Books-Corpus  (800M words) [Zhu et al. 2015] and English Wikipedia."
    assert check_claim("It used BooksCorpus.", 1, messy, hits).problem == ""


def test_an_invented_quote_is_caught(hits):
    claim = check_claim("It used tweets.", 1, "we also train on five billion tweets", hits)
    assert claim.quote is None
    assert "not in the paper" in claim.problem


def test_a_changed_number_is_caught(hits):
    assert "900" in check_claim("BooksCorpus has 900M words.", 1, REAL, hits).problem
    assert check_claim("Wikipedia has 2500M words.", 1, REAL, hits).problem == ""


def test_a_tiny_quote_proves_nothing(hits):
    assert "no usable quote" in check_claim("It is good.", 1, "the model", hits).problem


def test_replies_that_are_not_clean_json(hits):
    fenced = '```json\n{"answered": false, "claims": []}\n```'
    assert read_reply(fenced, hits) == []
    for bad in ("Sorry, I can't.", '{"claims": 3}', '{"claims": ["text"]}', "}{"):
        with pytest.raises(ModelError):
            read_reply(bad, hits)


@pytest.fixture
def server():
    """A stand-in for the model's API."""

    class Handler(BaseHTTPRequestHandler):
        status, reply, seen = 200, "", {}

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            Handler.seen = {"key": self.headers["Authorization"], **json.loads(body)}
            self.send_response(Handler.status)
            self.end_headers()
            message = {"choices": [{"message": {"content": Handler.reply}}]}
            self.wfile.write(json.dumps(message).encode())

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    Handler.provider = replace(PROVIDERS[0], url=f"http://127.0.0.1:{http.server_port}/")
    yield Handler
    http.shutdown()
    http.server_close()


def test_asks_the_model_and_checks_its_reply(hits, server):
    server.reply = json.dumps({"claims": [{"text": "BooksCorpus.", "passage": 1, "quote": REAL}]})
    claims = ask_model("Which corpus?", hits, server.provider, " key ")
    assert claims[0].quote.passage.page == 5
    assert server.seen["key"] == "Bearer key"
    assert "Which corpus?" in server.seen["messages"][1]["content"]


@pytest.mark.parametrize(
    ("status", "message"), [(401, "did not accept"), (429, "limit"), (404, "model"), (500, "500")]
)
def test_errors_say_what_to_do(hits, server, status, message):
    server.status = status
    with pytest.raises(ModelError, match=message):
        ask_model("Which corpus?", hits, server.provider, "key")


def test_download_marks_claims_that_failed(hits):
    bad = check_claim("It used tweets.", 1, "we also train on five billion tweets", hits)
    text = to_markdown("Which corpus?", [bad], best_quotes(hits))
    assert "Not verified" in text
    assert "bert.pdf, page 5" in text
