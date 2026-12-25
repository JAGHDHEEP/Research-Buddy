"""Find the passages, and the sentences inside them, that answer a question.

Three steps:
1. Score every passage by keywords (BM25) and by meaning (vector similarity).
2. Combine those scores with a few simple facts about the passage, using a logistic
   regression trained on 2,000 questions with hand-marked evidence (see eval/train.py).
3. Do the same for the sentences inside the best passages, to know what to highlight.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .document import Paper
from .embed import Embedder
from .passages import Passage, join, split_paper
from .words import STOPWORDS, WORD, count_words, keywords

RANKER_FILE = Path(__file__).parent / "model" / "ranker.json"
MIN_LABEL_WORDS = 5
TABLE_SMALL_WORDS = 0.1  # sentences need "the" and "of", rows of a table do not
CONTEXT_CHARS = 4000  # how much text to return: the prototype's 5 chunks of 800

ASKS_FOR_NUMBER = re.compile(
    r"\b(how (many|much|big|large|long)|size|number|percent|score|accuracy|performance)\b", re.I
)
ABOUT_OTHER_PAPERS = re.compile(r"related|background|previous", re.I)
ABOUT_THE_WORK = re.compile(
    r"data|corpus|corpora|experiment|setup|setting|implement|training", re.I
)
NUMBER = re.compile(r"\d[\d.,]*")

# "What is this paper about?" is the first thing people ask, but the training questions
# never ask it (their writers had already read the abstract). So this one is a plain rule:
# look in the sections that sum the paper up, for sentences where the authors say "we".
ASKS_FOR_SUMMARY = re.compile(
    r"^(please )?(summari[sz]e|give .*summary|tl;?dr|overview)\b"
    r"|\b(main|key|core) (idea|point|finding|contribution|result|takeaway|goal|claim)s?\b"
    r"|\bcontributions? of (the|this) (paper|work|study)\b"
    r"|\b(paper|work|study|article) (is |all )*about$"
    r"|^what (do|does|did) (the|this|these) (paper|work|study|article|authors?)"
    r" (propose|introduce|present|contribute|show|find|do)$",
    re.I,
)
SUMS_UP = re.compile(r"introduction|conclusions?|discussion|summary", re.I)
INTRODUCTION = re.compile(r"\W*(?:[\dIVX]+[.\s]+)?introduction\b", re.I)
FRONT_MATTER = re.compile(
    r"@|arxiv:|equal contribution|corresponding author|universit(y|é|ät)|department of", re.I
)
AUTHORS_SAY = re.compile(
    r"\b(we|I|this (paper|work|article|study|survey|letter)|our (work|paper|method|approach|\w+)) "
    r"(\w+ ){0,2}(propos|introduc|present|show|find|found|describ|develop|demonstrat|study|studie"
    r"|contribut|report|investigat|explor|apply|appli|provid|observ|review|release|survey|measur"
    r"|deriv|prove|establish|examin|analy|argue|construct|design|synthesi[sz]|ask|identif|quantif)",
    re.I,
)
IN_THIS_PAPER = re.compile(r"\bin this (paper|work|article|study|letter)\b|^here,? we\b", re.I)

# The same goes for "What are the limitations?". It is about the paper itself, but the word is
# also used for the limits of hardware, budgets and other people's methods.
ASKS_FOR_LIMITS = re.compile(
    r"^what (are|were) (the |its |their |some )?(main |key )?"
    r"(limitations?|weakness(es)?|shortcomings?|drawbacks?)"
    r"( of (the|this|their) (paper|work|study|article|method|approach|model|authors?))?$",
    re.I,
)
LIMITS_OF_THINGS = re.compile(
    r"\b(hardware|memory|comput\w+|resource|space|time|budget|length|page|token) limitations?\b",
    re.I,
)
LIMITS_TITLE = re.compile(r"limitation|threats to validity|caveats?\b", re.I)
ADMITS_LIMITS = re.compile(
    r"\blimitations?\b|\bcaveats?\b|\bshortcomings?\b|\b(is|are|was|were|remains?) limited\b"
    r"|\bfuture (work|research|stud)|\b(we|our \w+|this \w+) (cannot|(do|does|did|could|can) not)\b"
    r"|\bbeyond the scope\b|\bremains? (open|unclear|to be)\b",
    re.I,
)


PASSAGE_FEATURES = [
    "keywords, share of best",
    "keywords",
    "meaning",
    "meaning of best sentence",
    "keywords in neighbours",
    "meaning of heading",
    "length",
    "numbers",
    "numbers, if asked for one",
    "in related work",
    "in data or experiments",
]
SENTENCE_FEATURES = ["passage score", "meaning", "numbers", "numbers, if asked for one"]


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float  # 0 to 1: how likely this passage holds evidence
    sentence_scores: tuple[float, ...]  # the same, for each of its sentences


@dataclass(frozen=True)
class Quote:
    """Words copied from a paper, with the place they came from."""

    paper: str
    page: int  # 0 when the file has no fixed pages
    section: str
    page_text: str = field(repr=False)
    start: int  # offsets into the page's text
    end: int
    score: float = 1.0
    before: str = ""  # the start of the sentence, if that is on the page before
    after: str = ""  # the end of the sentence, if that is on the next page

    @property
    def text(self) -> str:
        return self.page_text[self.start : self.end].replace("\n", " ")

    @property
    def full_text(self) -> str:
        """The whole sentence, also when a page break cuts it in two."""
        text = join(self.before, self.text, self.after)
        at_end = self.page and self.end == len(self.page_text) and not self.after
        return text + (" …" if at_end and text[-1:].isalnum() else "")

    @property
    def place(self) -> str:
        """For example "Page 5, Training"."""
        return ", ".join(filter(None, [f"Page {self.page}" if self.page else "", self.section]))


def quote_from(passage: Passage, start: int, end: int, score: float = 1.0) -> Quote:
    p = passage
    before = p.before if start == p.start else ""
    after = p.after if end == p.end else ""
    return Quote(p.paper, p.page, p.section, p.page_text, start, end, score, before, after)


class BM25:
    """Keyword search: rare words count more, repeats count less, long texts are not favoured."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        counts = [Counter(keywords(text)) for text in texts]
        lengths = np.array([sum(c.values()) for c in counts], dtype=float)
        self.size = len(texts)
        self.k1 = k1
        self.norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1)) if texts else lengths
        self.postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, count in enumerate(counts):
            for word, times in count.items():
                rows, values = self.postings.setdefault(word, ([], []))
                rows.append(i)
                values.append(times)

    def scores(self, question: str) -> np.ndarray:
        out = np.zeros(self.size)
        for word in keywords(question):
            if word not in self.postings:
                continue
            rows, values = self.postings[word]
            times = np.array(values, dtype=float)
            rarity = np.log(1 + (self.size - len(rows) + 0.5) / (len(rows) + 0.5))
            out[rows] += rarity * times * (self.k1 + 1) / (times + self.norm[rows])
        return out


class Index:
    """All passages of the loaded papers, ready to be searched."""

    def __init__(self, papers: list[Paper], embedder: Embedder, ranker: dict | None = None):
        self.papers = {paper.name: paper for paper in papers}
        self.passages = [p for paper in papers for p in split_paper(paper)]
        self.embedder = embedder
        self.ranker = ranker or json.loads(RANKER_FILE.read_text())
        texts = [p.text for p in self.passages]
        self.bm25 = BM25([f"{p.section} {p.text}" for p in self.passages])
        self.vectors = embedder.embed(texts)
        self.heading_vectors = embedder.embed([p.section for p in self.passages])
        sentences = [s.text for p in self.passages for s in p.sentences]
        self.sentence_vectors = embedder.embed(sentences)
        self.first_sentence = np.cumsum([0] + [len(p.sentences) for p in self.passages])
        self.length = np.log([max(30, len(t)) for t in texts]) if texts else np.zeros(0)
        self.numbers = np.array([_count_numbers(t) for t in texts])
        self.is_related = np.array(
            [bool(ABOUT_OTHER_PAPERS.search(p.section)) for p in self.passages]
        )
        self.is_work = np.array([bool(ABOUT_THE_WORK.search(p.section)) for p in self.passages])
        self.is_opening = _before_introduction(self.passages)
        self.is_table = np.array([_share_of_small_words(t) < TABLE_SMALL_WORDS for t in texts])
        if self.is_table.sum() * 2 > len(texts):
            self.is_table[:] = False  # not tables: the paper is in another language

    def missing_words(self, question: str) -> list[str]:
        """The question's key words that are nowhere in the papers, if that is most of them.

        Search always returns *something*. This is a plain sign that it may be the wrong thing.
        """
        if ASKS_FOR_SUMMARY.search(question.strip(" ?.!")):
            return []  # a paper that proposes something need not use the word "propose"
        words = [w for w in WORD.findall(question) if keywords(w)]
        missing = [w for w in words if not set(keywords(w)) & self.bm25.postings.keys()]
        return missing if len(missing) * 2 >= len(words) else []

    def search(self, question: str, budget: int = CONTEXT_CHARS, paper: str = "") -> list[Hit]:
        """The best passages, best first, up to `budget` characters in total.

        With several papers loaded, `paper` limits the search to one of them.
        """
        if not self.passages:
            return []
        scores = _predict(self.ranker["passage"], self.passage_features(question))
        scores = _boost(scores, -2.0 * self.is_table)
        plain_question = question.strip(" ?.!")
        rule = None
        if ASKS_FOR_SUMMARY.search(plain_question):
            rule = _summary_bonus
        elif ASKS_FOR_LIMITS.search(plain_question):
            rule = _limits_bonus
        if rule:
            bonus = [
                rule(p, opening) for p, opening in zip(self.passages, self.is_opening, strict=True)
            ]
            scores = _boost(scores, [passage for passage, _ in bonus])
        chosen, used = [], 0
        for i in np.argsort(-scores, kind="stable"):
            if paper and self.passages[i].paper != paper:
                continue
            size = self.passages[i].end - self.passages[i].start
            if chosen and used + size > budget:
                break
            chosen.append(int(i))
            used += size
        if not chosen:
            return []
        sentence_scores = _predict(
            self.ranker["sentence"], self.sentence_features(question, chosen, scores)
        )
        if rule:
            sentence_scores = _boost(sentence_scores, [x for i in chosen for x in bonus[i][1]])
        hits, at = [], 0
        for i in chosen:
            count = len(self.passages[i].sentences)
            own = tuple(float(s) for s in sentence_scores[at : at + count])
            hits.append(Hit(self.passages[i], float(scores[i]), own))
            at += count
        return hits

    def passage_features(self, question: str) -> np.ndarray:
        """One row per passage, one column per name in PASSAGE_FEATURES."""
        bm25 = self.bm25.scores(question)
        vector = self.embedder.embed([question])[0]
        meaning = self.vectors @ vector
        best_sentence = np.maximum.reduceat(
            self.sentence_vectors @ vector, self.first_sentence[:-1]
        )
        padded = np.concatenate([[0], bm25, [0]])
        neighbours = (padded[:-2] + padded[2:]) / 2
        wants_number = float(bool(ASKS_FOR_NUMBER.search(question)))
        return np.column_stack(
            [
                _share(bm25),
                _standardise(bm25),
                _standardise(meaning),
                _standardise(best_sentence),
                _standardise(neighbours),
                self.heading_vectors @ vector,
                self.length,
                self.numbers,
                self.numbers * wants_number,
                self.is_related,
                self.is_work,
            ]
        )

    def sentence_features(
        self, question: str, chosen: list[int], passage_scores: np.ndarray
    ) -> np.ndarray:
        """One row per sentence of the chosen passages, columns as in SENTENCE_FEATURES."""
        owner = [i for i in chosen for _ in self.passages[i].sentences]
        rows = [
            row for i in chosen for row in range(self.first_sentence[i], self.first_sentence[i + 1])
        ]
        meaning = self.sentence_vectors[rows] @ self.embedder.embed([question])[0]
        numbers = np.array(
            [_count_numbers(s.text) for i in chosen for s in self.passages[i].sentences]
        )
        wants_number = float(bool(ASKS_FOR_NUMBER.search(question)))
        return np.column_stack(
            [
                _logit(passage_scores[owner]),
                _standardise(meaning),
                numbers,
                numbers * wants_number,
            ]
        )


def best_quotes(hits: list[Hit], count: int = 3) -> list[Quote]:
    """The sentences most likely to hold the answer, best first."""
    quotes = [
        quote_from(hit.passage, sentence.start, sentence.end, score)
        for hit in hits
        for sentence, score in zip(hit.passage.sentences, hit.sentence_scores, strict=True)
        if _is_readable(sentence.text)
    ]
    unique = {quote.full_text: quote for quote in sorted(quotes, key=lambda quote: quote.score)}
    return sorted(unique.values(), key=lambda quote: -quote.score)[:count]


def _is_readable(text: str) -> bool:
    """Leave out the labels of figures: a few words without a full stop."""
    return count_words(text) >= MIN_LABEL_WORDS or text.endswith((".", "!", "?", "。"))


def _before_introduction(passages: list[Passage]) -> list[bool]:
    """Which passages are the abstract, whatever stands above it.

    Some journals print it without a heading, and then the paper's title can look like one.
    """
    first: dict[str, int] = {}
    for i, passage in enumerate(passages):
        if passage.page <= 3 and INTRODUCTION.match(passage.section):
            first.setdefault(passage.paper, i)
    return [
        i < first[p.paper] if p.paper in first else p.page <= 1 and not p.section
        for i, p in enumerate(passages)
    ]


def _summary_bonus(passage: Passage, is_opening: bool) -> tuple[float, list[float]]:
    """How much a passage, and each of its sentences, gains when the question is what it's about."""
    says = [bool(AUTHORS_SAY.search(s.text)) for s in passage.sentences]
    names = [bool(FRONT_MATTER.search(s.text)) for s in passage.sentences]
    if any(names) and not any(a and not b for a, b in zip(says, names, strict=True)):
        bonus = -3.0  # names and addresses only
    elif is_opening or re.match("abstract", passage.section, re.I):
        bonus = 6.0
    else:
        bonus = 3.0 * bool(SUMS_UP.search(passage.section))
    return bonus, [
        bonus / 4 + 2.0 * a + 1.0 * bool(a and IN_THIS_PAPER.search(s.text)) - 4.0 * b
        for s, a, b in zip(passage.sentences, says, names, strict=True)
    ]


def _limits_bonus(passage: Passage, is_opening: bool) -> tuple[float, list[float]]:
    """The same, for a question about the limits of the paper."""
    admits = [
        bool(ADMITS_LIMITS.search(LIMITS_OF_THINGS.sub("", s.text))) for s in passage.sentences
    ]
    section = passage.section
    if LIMITS_TITLE.search(section):
        bonus = 6.0
    elif is_opening or INTRODUCTION.match(section) or ABOUT_OTHER_PAPERS.search(section):
        bonus = -2.0  # these talk about the limits of earlier papers
    else:
        bonus = 1.5 * any(admits) + 1.5 * bool(SUMS_UP.search(section))
    return bonus, [bonus / 4 + 2.0 * a for a in admits]


def _share_of_small_words(text: str) -> float:
    words = WORD.findall(text.lower())
    return sum(word in STOPWORDS for word in words) / max(1, len(words))


def _count_numbers(text: str) -> float:
    return min(5, len(NUMBER.findall(text))) / 5


def _share(values: np.ndarray) -> np.ndarray:
    return values / max(values.max(), 1e-9)


def _standardise(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / (values.std() + 1e-9)


def _predict(model: dict, features: np.ndarray) -> np.ndarray:
    """Logistic regression: a weighted sum squeezed into 0..1."""
    scaled = (features - np.array(model["mean"])) / np.array(model["scale"])
    return _sigmoid(scaled @ np.array(model["weights"]) + model["bias"])


def _boost(scores: np.ndarray, amounts: list[float] | np.ndarray) -> np.ndarray:
    return _sigmoid(_logit(scores) + np.array(amounts))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def _logit(scores: np.ndarray) -> np.ndarray:
    scores = np.clip(scores, 1e-6, 1 - 1e-6)
    return np.log(scores / (1 - scores))
