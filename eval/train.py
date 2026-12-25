"""Train the two small models in research_buddy/model/ranker.json.

    python -m eval.train

Uses QASPER's training papers only. Takes about a minute on a laptop.
"""

from __future__ import annotations

import json
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from research_buddy.embed import Embedder
from research_buddy.search import (
    CONTEXT_CHARS,
    PASSAGE_FEATURES,
    RANKER_FILE,
    SENTENCE_FEATURES,
    Index,
    _predict,
)

from .metrics import coverage, take
from .qasper import load_split


def fit(names: list[str], rows: list[np.ndarray], labels: list[np.ndarray]) -> dict:
    features, target = np.vstack(rows), np.concatenate(labels)
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(max_iter=1000).fit(scaler.transform(features), target)
    return {
        "features": names,
        "mean": [round(float(v), 5) for v in scaler.mean_],
        "scale": [round(float(v), 5) for v in scaler.scale_],
        "weights": [round(float(v), 5) for v in model.coef_[0]],
        "bias": round(float(model.intercept_[0]), 5),
    }


def main() -> None:
    embedder = Embedder()
    placeholder = {"passage": {}, "sentence": {}}
    work = []
    for example in load_split("train"):
        questions = [q for q in example.questions if q.gold]
        if questions:
            work.append((Index([example.paper], embedder, placeholder), questions))

    rows, labels = [], []
    for index, questions in work:
        # QASPER's question writers had read the abstract, so they never ask about it. A
        # model trained on that learns "avoid the abstract", which is wrong for real users.
        keep = np.array([not re.match("abstract", p.section, re.I) for p in index.passages])
        spans = [(p.page, p.start, p.end) for p in index.passages]
        for question in questions:
            rows.append(index.passage_features(question.text)[keep])
            labels.append(np.array([coverage([s], question.gold) > 0.3 for s in spans])[keep])
    passage_model = fit(PASSAGE_FEATURES, rows, labels)

    rows, labels = [], []
    for index, questions in work:
        spans = [(p.page, p.start, p.end) for p in index.passages]
        for question in questions:
            scores = _predict(passage_model, index.passage_features(question.text))
            picked = set(take(np.argsort(-scores, kind="stable"), spans, budget=CONTEXT_CHARS))
            chosen = [i for i, span in enumerate(spans) if span in picked]
            rows.append(index.sentence_features(question.text, chosen, scores))
            labels.append(
                np.array(
                    [
                        is_evidence((index.passages[i].page, s.start, s.end), question.gold)
                        for i in chosen
                        for s in index.passages[i].sentences
                    ]
                )
            )
    sentence_model = fit(SENTENCE_FEATURES, rows, labels)

    RANKER_FILE.write_text(
        json.dumps({"passage": passage_model, "sentence": sentence_model}, indent=1) + "\n"
    )
    for model in (passage_model, sentence_model):
        for name, weight in zip(model["features"], model["weights"], strict=True):
            print(f"{weight:+.2f}  {name}")
        print()


def is_evidence(sentence: tuple[int, int, int], gold: list[list[tuple[int, int, int]]]) -> bool:
    """At least half of the sentence was highlighted by one of the annotators."""
    page, start, end = sentence
    return any(
        page == other and min(end, b) - max(start, a) > (end - start) / 2
        for spans in gold
        for other, a, b in spans
    )


if __name__ == "__main__":
    main()
