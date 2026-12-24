import json

import numpy as np
import pytest

from research_buddy.document import Page, Paper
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
