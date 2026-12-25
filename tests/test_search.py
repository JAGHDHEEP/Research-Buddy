import json

import numpy as np
import pytest

from research_buddy.document import Page, Paper, Section
from research_buddy.search import (
    BM25,
    CONTEXT_CHARS,
    PASSAGE_FEATURES,
    RANKER_FILE,
    SENTENCE_FEATURES,
    Index,
    best_quotes,
)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Which corpus was used for pre-training?", "BooksCorpus (800M words)"),
        ("How many parameters does BERT large have?", "340M parameters"),
        ("What learning rates were tried for fine-tuning?", "among 5e-5, 4e-5, 3e-5, and 2e-5"),
        ("What does this paper propose?", "We introduce a new language representation model"),
    ],
)
def test_finds_the_right_sentence_in_a_real_paper(index, question, expected):
    quotes = best_quotes(index.search(question))
    assert any(expected in quote.text for quote in quotes)


def test_stays_within_the_budget(index):
    hits = index.search("What is masked language modelling?")
    assert sum(len(hit.passage.text) for hit in hits) <= CONTEXT_CHARS
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_missing_words_are_reported_only_when_they_are_most_of_the_question(index):
    assert index.missing_words("Do bananas ripen in Zanzibar?") == ["bananas", "ripen", "Zanzibar"]
    assert index.missing_words("How large is BERT in Zanzibar and in English Wikipedia?") == []
    assert index.missing_words("???") == []


def test_rare_words_count_more():
    bm25 = BM25(["the model model model", "the model uses dropout", "the model is large"])
    assert bm25.scores("model dropout").argmax() == 1


def test_odd_input_does_not_crash(index, embedder):
    for question in ["", "?", "中文", "a" * 5000]:
        index.search(question)
    assert Index([], embedder).search("anything") == []
    one = Index([Paper("p", [Page(1, "Only one sentence is here.")])], embedder)
    assert best_quotes(one.search("sentence"))[0].text == "Only one sentence is here."


def test_related_words_are_close(embedder):
    car, vehicle, banana = embedder.embed(["the car", "a vehicle", "a banana"])
    assert car @ vehicle > car @ banana + 0.2
    assert np.isclose(car @ car, 1)


def test_ranker_file_matches_the_code():
    ranker = json.loads(RANKER_FILE.read_text())
    assert ranker["passage"]["features"] == PASSAGE_FEATURES
    assert ranker["sentence"]["features"] == SENTENCE_FEATURES


def paper(*sections):
    """A paper with one section per page."""
    return Paper(
        "p", [Page(i, text, [Section(title, 0, 0)]) for i, (title, text) in enumerate(sections, 1)]
    )


def first_quote(embedder, paper, question):
    return best_quotes(Index([paper], embedder).search(question))[0].text


def test_the_abstract_is_found_without_its_heading(embedder):
    whales = paper(
        ("Songs of the Whale", "Whales sing. In this work, we measure how far their songs travel."),
        ("1 Introduction", "We present earlier work on songs. Many people proposed to listen."),
        ("Results", "We present a table of songs. We propose to read it from left to right."),
    )
    answer = first_quote(embedder, whales, "What does this paper propose?")
    assert "we measure how far" in answer


def test_limitations_are_those_of_the_paper_itself(embedder):
    whales = paper(
        ("Introduction", "A limitation of earlier studies is that they had no microphones."),
        ("Setup", "Because of hardware limitations we stored the songs in small files."),
        ("Discussion", "Our songs all come from one ocean. We did not record any whales at night."),
    )
    assert "at night" in first_quote(embedder, whales, "What are the limitations?")
    # A question about someone else's limits is an ordinary question.
    assert "microphones" in first_quote(
        embedder, whales, "What limitation do earlier studies have?"
    )


def test_rows_of_a_table_do_not_crowd_out_sentences(embedder):
    table = "Whale songs length km blue 12 fin 9 grey 7 orca 3 whale songs length km min max avg"
    sentence = "The length of the songs of a whale is between three and twelve minutes in the sea."
    whales = paper(("Results", table), ("Results", sentence))
    assert first_quote(embedder, whales, "What is the length of whale songs?") == sentence


def test_a_sentence_on_two_pages_is_shown_whole_and_once(embedder):
    pages = [Page(1, "The first half of a sentence about"), Page(2, "whales and boats.")]
    index = Index([Paper("p", pages)], embedder)
    for question in ("sentence about whales", "first half of a sentence", "boats"):
        quotes = best_quotes(index.search(question))
        assert [q.full_text for q in quotes] == [
            "The first half of a sentence about whales and boats."
        ]


def test_a_sentence_that_the_page_cuts_off(embedder):
    pages = [Page(1, "The first half of a sentence about"), Page(2, "Figure 1. A boat.")]
    quote = best_quotes(Index([Paper("p", pages)], embedder).search("first half of a sentence"))[0]
    assert quote.full_text == "The first half of a sentence about …"


def test_a_paper_in_another_language_is_not_one_big_table(embedder):
    french = "Les baleines chantent pendant douze minutes dans la mer froide du nord."
    english = "The whales sing for twelve minutes in the cold sea of the north."
    whales = paper(("Abstract", english), ("Chant", french), ("Chant", french[::-1]))
    assert not Index([whales], embedder).is_table.any()
