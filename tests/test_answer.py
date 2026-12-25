import json
import threading
from dataclasses import replace
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from research_buddy.answer import (
    PROVIDERS,
    ModelError,
    ask_model,
    check_claim,
    find_words,
    read_reply,
    to_markdown,
)
from research_buddy.document import Page, Paper
from research_buddy.search import Index, best_quotes


@pytest.fixture(scope="module")
def hits(index):
    return index.search("Which corpus was used for pre-training?")


@pytest.fixture(scope="module")
def papers(index):
    return index.papers


REAL = "we use the BooksCorpus (800M words) (Zhu et al., 2015) and English Wikipedia"


def test_a_real_quote_is_found_even_with_the_wrong_passage_number(hits, papers):
    for number in (1, 5, 99, "two", None):
        claim = check_claim("It used BooksCorpus.", number, REAL, hits, papers)
        assert claim.problem == ""
        assert claim.quote.text == REAL
        assert claim.quote.page == 5


def test_case_spacing_and_punctuation_do_not_matter(hits, papers):
    messy = "We use the Books-Corpus  (800M words) [Zhu et al. 2015] and English Wikipedia."
    assert check_claim("It used BooksCorpus.", 1, messy, hits, papers).problem == ""


def test_an_invented_quote_is_caught(hits, papers):
    claim = check_claim("It used tweets.", 1, "we also train on five billion tweets", hits, papers)
    assert claim.quote is None
    assert "not in the paper" in claim.problem


def test_a_changed_number_is_caught(hits, papers):
    assert "900" in check_claim("BooksCorpus has 900M words.", 1, REAL, hits, papers).problem
    assert check_claim("Wikipedia has 2500M words.", 1, REAL, hits, papers).problem == ""


def test_a_tiny_quote_proves_nothing(hits, papers):
    assert "no usable quote" in check_claim("It is good.", 1, "the model", hits, papers).problem


def test_replies_that_are_not_clean_json(hits, papers):
    fenced = '```json\n{"answered": false, "claims": []}\n```'
    assert read_reply(fenced, hits, papers) == []
    for bad in ("Sorry, I can't.", '{"claims": 3}', '{"claims": ["text"]}', "}{"):
        with pytest.raises(ModelError):
            read_reply(bad, hits, papers)


@pytest.fixture
def server():
    """A stand-in for the model's API."""

    class Handler(BaseHTTPRequestHandler):
        status, reply, raw, seen = 200, "", None, {}

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            Handler.seen = {"key": self.headers["Authorization"], **json.loads(body)}
            self.send_response(Handler.status)
            self.end_headers()
            message = {"choices": [{"message": {"content": Handler.reply}}]}
            self.wfile.write(json.dumps(Handler.raw or message).encode())

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    Handler.provider = replace(PROVIDERS[0], url=f"http://127.0.0.1:{http.server_port}/")
    yield Handler
    http.shutdown()
    http.server_close()


def test_asks_the_model_and_checks_its_reply(hits, papers, server):
    server.reply = json.dumps({"claims": [{"text": "BooksCorpus.", "passage": 1, "quote": REAL}]})
    claims = ask_model("Which corpus?", hits, papers, server.provider, " key ")
    assert claims[0].quote.page == 5
    assert server.seen["key"] == "Bearer key"
    assert "Which corpus?" in server.seen["messages"][1]["content"]


@pytest.mark.parametrize(
    ("status", "message"), [(401, "did not accept"), (429, "limit"), (404, "model"), (500, "500")]
)
def test_errors_say_what_to_do(hits, papers, server, status, message):
    server.status = status
    with pytest.raises(ModelError, match=message):
        ask_model("Which corpus?", hits, papers, server.provider, "key")


def test_download_marks_claims_that_failed(hits, papers):
    bad = check_claim("It used tweets.", 1, "we also train on five billion tweets", hits, papers)
    text = to_markdown("Which corpus?", [bad], best_quotes(hits))
    assert "Not verified" in text
    assert "bert.pdf, Page 5" in text


TEXT = (
    "We trained BERT-large on 1.5 million state-of-\nthe-art factual pairs, scoring −2.5 points. "
    "The oﬃce gained 15% (3,200 of 21,000) over 5–10 runs."
)


@pytest.mark.parametrize(
    "quote",
    [
        "trained BERT large on 1.5 million",
        "scoring -2.5 points",
        "The office gained 15 %",
        "3200 of 21000 over",
        "over 5-10 runs",
        "We trained BERT-large ... The office gained",
    ],
)
def test_harmless_differences_are_accepted(quote):
    assert find_words(quote, TEXT)


@pytest.mark.parametrize(
    "quote",
    [
        "on 15 million state",  # 1.5 became 15
        "5 million state-of-the-art",  # starts inside a number
        "scoring 2.5 points",  # lost its minus sign
        "ual pairs, scoring",  # starts inside a word
        "over 510 runs",
        "The office gained ... We trained BERT-large",  # wrong order
        "...",
        "",
    ],
)
def test_differences_that_change_the_meaning_are_not(quote):
    assert find_words(quote, TEXT) is None


def test_a_quote_may_cross_two_passages(index, papers):
    """These used to be reported as invented."""
    hits = index.search("Which corpus was used for pre-training?")
    page = papers["bert.pdf"].pages[4]
    ends = [p.end for p in index.passages if p.page == 5 and p.end + 60 < len(page.text)]
    quote = page.text[ends[0] - 60 : ends[0] + 60].split(" ", 1)[1].rsplit(" ", 1)[0]
    assert check_claim("Something.", 1, quote, hits, papers).quote.page == 5


def test_a_quote_may_come_from_any_page(papers, index):
    hits = index.search("Which corpus was used for pre-training?")
    quote = "we propose a new language representation model"
    assert not any(find_words("BERT is conceptually simple", hit.passage.text) for hit in hits)
    claim = check_claim("Simple.", 1, "BERT is conceptually simple and empirically", hits, papers)
    assert (claim.quote.page, claim.quote.section, claim.problem) == (1, "Abstract", "")
    assert check_claim("New.", 1, quote, hits, papers).quote is None


def test_numbers_can_be_written_in_other_ways(hits, papers):
    for text in ("BooksCorpus has 800.0M words.", "Wikipedia has 2,500M words."):
        assert check_claim(text, 1, REAL, hits, papers).problem == ""


def test_the_model_can_say_no_and_cannot_flood_the_page(hits, papers):
    claim = {"text": "It used BooksCorpus.", "passage": 1, "quote": REAL}
    no = json.dumps({"answered": False, "claims": [claim]})
    many = json.dumps({"claims": [claim] * 50 + [{"text": " ", "quote": REAL}]})
    assert read_reply(no, hits, papers) == []
    assert len(read_reply(many, hits, papers)) == 8


def test_reasons_and_broken_connections_are_reported(hits, papers, server, monkeypatch):
    server.status, server.raw = 400, {"error": {"message": "This model cannot write JSON."}}
    with pytest.raises(ModelError, match="cannot write JSON"):
        ask_model("Which corpus?", hits, papers, server.provider, "key")
    server.status, server.raw = 200, ["not", "a", "chat"]
    with pytest.raises(ModelError, match="cannot read"):
        ask_model("Which corpus?", hits, papers, server.provider, "key")
    with pytest.raises(ModelError, match="Copy it again"):
        ask_model("Which corpus?", hits, papers, server.provider, "ключ")

    def cut_off(*args, **kwargs):
        raise IncompleteRead(b"")

    monkeypatch.setattr("urllib.request.urlopen", cut_off)
    with pytest.raises(ModelError, match="Could not reach"):
        ask_model("Which corpus?", hits, papers, server.provider, "key")


def test_a_quote_may_run_over_a_page_break():
    pages = [
        Page(1, "We like boats. The whales sang all"),
        Page(2, "night long near the coast. End."),
    ]
    papers = {"p": Paper("p", pages)}
    claim = check_claim("Songs.", 1, "whales sang all night long near", [], papers)
    assert claim.problem == ""
    assert (claim.quote.page, claim.quote.text) == (1, "whales sang all")
    assert claim.quote.full_text == "whales sang all night long near"
    assert check_claim("Songs.", 1, "whales sang all day long near", [], papers).quote is None
    assert "> whales sang all night long near" in to_markdown("Songs?", [claim], [])


def test_a_number_on_the_next_page_is_near_the_quote(embedder):
    pages = [Page(1, "In this sea the whales sang for about"), Page(2, "twenty or 21 minutes.")]
    index = Index([Paper("p", pages)], embedder)
    hits = index.search("How long did the whales sing?")
    claim = check_claim("They sang for 21 minutes.", 1, "the whales sang for", hits, index.papers)
    assert claim.problem == ""


def test_a_shortened_quote_whose_first_words_come_twice():
    text = f"The model is old. {'It goes on and on. ' * 20}The model of this paper has two layers."
    start, end = find_words("The model ... has two layers", text)
    assert text[start:end] == "The model of this paper has two layers"
    assert find_words("The model is old ... has two layers", text) is None  # too far apart
