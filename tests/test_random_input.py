"""Throw nonsense at the app. Whatever comes in, some promises must hold.

The seeds are fixed, so a failure can be repeated. This kind of test found four crashes that
nobody would have thought to write a test for.
"""

import contextlib
import itertools
import json
import random
import re

import pytest

from research_buddy.answer import ModelError, read_reply
from research_buddy.document import Paper, RawPage, UnreadableFile, clean_pages, load
from research_buddy.passages import split_paper, split_sentences
from research_buddy.search import Index, Quote, best_quotes
from research_buddy.view import page_image

PIECES = [
    *("the ", "We ", "model ", "data. ", "e.g. ", "al. ", "1.5 ", "3. ", "2.1 ", "ABC", "x", " "),
    *("\n", "\r\n", "\n\n", "-\n", "\x02\r\n", "\u00ad\n", "\ufffe", "\t", "\x0b", "\x85"),
    *("•", "“", "”", "(", ")", "[1] ", "!", "?", "...", "…", "@", "https://a.b/c ", "2019 "),
    *("References\n", "1 Introduction\n", "Abstract\n", "A Appendix\n", "\u2028", "\u0301"),
    *("é", "ﬁ", "\x80", "\x8a", "\x8c", "\x03", "\0", "\ud835\udc47", "\ud835", "\u00b4e"),
    *("中文。", "한국", "🙂", "−2", "1,000", "²", "½", "①", "٣", "İ", "ß", "ŉ"),
    "arXiv:1809.04267v1 [cs.CL] 12 Sep 2018",
]


def nonsense(rng, length):
    return "".join(rng.choice(PIECES) for _ in range(rng.randrange(length)))


def visible(text):
    return "".join(char for char in text if char.isalnum())


@pytest.mark.parametrize("seed", range(150))
def test_any_text(seed, embedder):
    rng = random.Random(seed)
    raw = []
    for _ in range(rng.randrange(1, 4)):
        text = nonsense(rng, 120)
        starts = [line.start() for line in re.finditer(r"[^\r\n]+", text)]
        fonts = {at: (rng.choice(["A", "A-Bold"]), rng.choice([8, 10, 12]), True) for at in starts}
        raw.append(RawPage(text, fonts if seed % 2 else {}))
    pages = clean_pages(raw, [(0, "Introduction"), (9, "x"), (0, "")], keep_index=True)
    for page, source in zip(pages, raw, strict=True):
        assert len(page.raw_index) == len(page.text)
        assert all(0 <= at <= len(source.text) for at in page.raw_index)
        # Cutting into sentences loses nothing.
        assert visible("".join(s.text for s in split_sentences(page.text))) == visible(page.text)

    paper = Paper("p", pages)
    for passage in split_paper(paper):
        assert all(passage.page_text[s.start : s.end] == s.text for s in passage.sentences)
        assert all(a.end <= b.start for a, b in itertools.pairwise(passage.sentences))

    index = Index([paper, Paper("q", pages[:1])], embedder)
    question = nonsense(rng, 12)
    hits = index.search(question, paper=rng.choice(["", "p", "q", "nowhere"]))
    index.missing_words(question)
    assert all(0 <= score <= 1 for hit in hits for score in (hit.score, *hit.sentence_scores))
    assert all(quote.full_text for quote in best_quotes(hits))
    with contextlib.suppress(ModelError):
        read_reply(json.dumps(any_json(rng)), hits, index.papers)


def any_json(rng, depth=0):
    """What a confused language model could send."""
    simple = [None, True, rng.randrange(-5, 99), 1e400, nonsense(rng, 6), [], {}]
    if depth > 3 or rng.random() < 0.3:
        return rng.choice(simple)
    if rng.random() < 0.3:
        return [any_json(rng, depth + 1) for _ in range(3)]
    keys = ["text", "quote", "passage", "claims", "answered"]
    return {key: any_json(rng, depth + 1) for key in keys if rng.random() < 0.8}


@pytest.mark.parametrize("seed", range(40))
def test_any_damage_to_a_pdf(seed, bert):
    rng = random.Random(seed)
    data = bytearray(bert.pdf)
    if seed % 4 == 0:
        del data[rng.randrange(len(data)) :]
    for _ in range(rng.choice([1, 10, 100, 1000])):
        data[rng.randrange(len(data))] = rng.randrange(256)
    try:
        paper = load("damaged.pdf", bytes(data))
    except UnreadableFile:
        return
    number = rng.randrange(len(paper.pages)) + 1
    text = paper.pages[number - 1].text
    quote = Quote(paper.name, number, "", text, 0, min(len(text), 200))
    image = page_image(paper, number, [quote], width=300)
    assert image is None or image.width == 300
