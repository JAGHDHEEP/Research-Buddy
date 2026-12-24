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
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .document import Paper
from .embed import Embedder
from .passages import Passage, split_paper

RANKER_FILE = Path(__file__).parent / "model" / "ranker.json"
MIN_QUOTE_WORDS = 5  # shorter "sentences" are mostly labels from figures
CONTEXT_CHARS = 4000  # how much text to return: the prototype's 5 chunks of 800

STOPWORDS = set(
    "a an and are as at author authors be been by can could did do does for from had has have "
    "how i if in into is it its of on or our paper that the their them then there these they "
    "this those to use used using was we were what when where which who whom why will with "
    "would you your".split()
)
SUFFIXES = (("sses", "ss"), ("ies", "y"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", ""))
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
SUMS_UP = re.compile(r"abstract|introduction|conclusion", re.I)
AUTHORS_SAY = re.compile(
    r"\b(we|this (paper|work)|our \w+) (\w+ )?"
    r"(propose|introduce|present|show|find|describe|develop|demonstrate|study|contribut)",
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

    passage: Passage
    start: int  # offsets into the page's text
    end: int
    score: float = 1.0

    @property
    def text(self) -> str:
        return self.passage.page_text[self.start : self.end].replace("\n", " ")


def keywords(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def _stem(word: str) -> str:
    """Trim common endings, so that "datasets" matches "dataset"."""
    for suffix, replacement in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            return word[: -len(suffix)] + replacement
    return word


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

    def missing_words(self, question: str) -> list[str]:
        """The question's key words that are nowhere in the papers, if that is most of them.

        Search always returns *something*. This is a plain sign that it may be the wrong thing.
        """
        words = [w for w in re.findall(r"\w+", question) if keywords(w)]
        missing = [w for w in words if not set(keywords(w)) & self.bm25.postings.keys()]
        return missing if len(missing) * 2 >= len(words) else []

    def search(self, question: str, budget: int = CONTEXT_CHARS) -> list[Hit]:
        """The best passages, best first, up to `budget` characters in total."""
        if not self.passages:
            return []
        scores = _predict(self.ranker["passage"], self.passage_features(question))
        summary = bool(ASKS_FOR_SUMMARY.search(question.strip(" ?.!")))
        if summary:
            scores = _boost(scores, [3.0 * bool(SUMS_UP.search(p.section)) for p in self.passages])
        chosen, used = [], 0
        for i in np.argsort(-scores, kind="stable"):
            size = self.passages[i].end - self.passages[i].start
            if chosen and used + size > budget:
                break
            chosen.append(int(i))
            used += size
        sentence_scores = _predict(
            self.ranker["sentence"], self.sentence_features(question, chosen, scores)
        )
        if summary:
            texts = [s.text for i in chosen for s in self.passages[i].sentences]
            sentence_scores = _boost(
                sentence_scores, [2.0 * bool(AUTHORS_SAY.search(t)) for t in texts]
            )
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
        Quote(hit.passage, sentence.start, sentence.end, score)
        for hit in hits
        for sentence, score in zip(hit.passage.sentences, hit.sentence_scores, strict=True)
        if len(sentence.text.split()) >= MIN_QUOTE_WORDS
    ]
    unique = {quote.text: quote for quote in sorted(quotes, key=lambda quote: quote.score)}
    return sorted(unique.values(), key=lambda quote: -quote.score)[:count]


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


def _boost(scores: np.ndarray, amounts: list[float]) -> np.ndarray:
    return _sigmoid(_logit(scores) + np.array(amounts))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def _logit(scores: np.ndarray) -> np.ndarray:
    scores = np.clip(scores, 1e-6, 1 - 1e-6)
    return np.log(scores / (1 - scores))
