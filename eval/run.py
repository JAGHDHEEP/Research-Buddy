"""Measure how well each search method finds the evidence in papers it has never seen.

    python -m eval.run                      # test split, under a minute
    python -m eval.run --split dev
    python -m eval.run --transformer DIR    # also run a real transformer (slow, optional)

Every method gets the same 4,000 characters, which is what the prototype sent to the LLM.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_buddy.embed import Embedder
from research_buddy.search import CONTEXT_CHARS, Index, Quote, best_quotes

from .baseline import split_with_offsets
from .metrics import bootstrap, coverage, take
from .qasper import Example, Span, load_split
from .train import is_evidence

RESULTS = Path(__file__).parent / "results.json"

RANDOM = "Random passages"
PROTOTYPE = "Prototype's method: 800-character chunks, embeddings only"
PROTOTYPE_BGE = "Prototype's method with a transformer (bge-small)"
KEYWORDS = "Keywords only (BM25)"
HYBRID = "Keywords + embeddings, equal weight"
OURS = "Research Buddy: trained ranker"


def standardise(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / (values.std() + 1e-9)


def evaluate(example: Example, embedder: Embedder, transformer=None) -> list[dict]:
    questions = [q for q in example.questions if q.gold]
    if not questions:
        return []
    rng = np.random.default_rng(0)
    index = Index([example.paper], embedder)
    spans = [(p.page, p.start, p.end) for p in index.passages]

    old_spans, old_texts = [], []
    for page in example.paper.pages:
        for start, end in split_with_offsets(page.text):
            old_spans.append((page.number, start, end))
            old_texts.append(page.text[start:end])
    old_vectors = embedder.embed(old_texts)
    old_transformer = transformer.embed(old_texts) if transformer else None

    rows = []
    for question in questions:
        vector = embedder.embed([question.text])[0]
        keywords = index.bm25.scores(question.text)
        meaning = index.vectors @ vector
        hits = index.search(question.text)
        found = {
            RANDOM: take(rng.permutation(len(spans)), spans, CONTEXT_CHARS),
            PROTOTYPE: take(order(old_vectors @ vector), old_spans, CONTEXT_CHARS),
            KEYWORDS: take(order(keywords), spans, CONTEXT_CHARS),
            HYBRID: take(order(standardise(keywords) + standardise(meaning)), spans, CONTEXT_CHARS),
            OURS: [(h.passage.page, h.passage.start, h.passage.end) for h in hits],
        }
        if transformer:
            query = transformer.embed_query(question.text)
            found[PROTOTYPE_BGE] = take(order(old_transformer @ query), old_spans, CONTEXT_CHARS)
        row = {name: coverage(chosen, question.gold) for name, chosen in found.items()}

        sentences = [Quote(h.passage, s.start, s.end) for h in hits for s in h.passage.sentences]
        by_meaning = order(embedder.embed([s.text for s in sentences]) @ vector)
        row["top3_meaning"] = any_evidence([sentences[i] for i in by_meaning[:3]], question.gold)
        row["top3_ours"] = any_evidence(best_quotes(hits, 3), question.gold)
        rows.append(row)
    return rows


def order(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, kind="stable")


def any_evidence(quotes: list[Quote], gold: list[list[Span]]) -> float:
    return float(any(is_evidence((q.passage.page, q.start, q.end), gold) for q in quotes))


def summarise(rows: list[dict]) -> dict:
    out = {}
    for name in rows[0]:
        values = np.array([row[name] for row in rows])
        low, high = bootstrap(values)
        out[name] = {"mean": round(float(values.mean()), 3), "ci": [round(low, 3), round(high, 3)]}
    return out


class Transformer:
    """bge-small-en-v1.5 through ONNX. Needs onnxruntime and tokenizers."""

    def __init__(self, folder: Path):
        import onnxruntime
        from tokenizers import Tokenizer

        self.session = onnxruntime.InferenceSession(str(folder / "model.onnx"))
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(512)
        self.tokenizer.enable_padding()

    def embed(self, texts: list[str], batch: int = 16) -> np.ndarray:
        out = np.zeros((len(texts), 384), dtype=np.float32)
        by_length = np.argsort([len(t) for t in texts])
        for at in range(0, len(texts), batch):
            rows = by_length[at : at + batch]
            encoded = self.tokenizer.encode_batch([texts[i] for i in rows])
            ids = np.array([e.ids for e in encoded])
            mask = np.array([e.attention_mask for e in encoded])
            inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": ids * 0}
            out[rows] = self.session.run(None, inputs)[0][:, 0]
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([f"Represent this sentence for searching relevant passages: {text}"])[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--transformer", type=Path, help="folder with model.onnx, tokenizer.json")
    parser.add_argument("--save", action="store_true", help=f"write {RESULTS.name}")
    args = parser.parse_args()

    embedder = Embedder()
    transformer = Transformer(args.transformer) if args.transformer else None
    examples = load_split(args.split)
    rows = [row for ex in examples for row in evaluate(ex, embedder, transformer)]
    summary = summarise(rows)

    print(f"QASPER {args.split}: {len(rows)} questions about {len(examples)} papers\n")
    print("Evidence found in 4,000 characters")
    for name, value in summary.items():
        if not name.startswith("top3"):
            print(f"  {value['mean']:.1%}  [{value['ci'][0]:.1%}, {value['ci'][1]:.1%}]  {name}")
    print("A top-3 sentence is evidence")
    print(f"  {summary['top3_meaning']['mean']:.1%}  Most similar sentences")
    print(f"  {summary['top3_ours']['mean']:.1%}  Research Buddy: trained ranker")
    gain = np.array([row[OURS] - row[PROTOTYPE_BGE if transformer else PROTOTYPE] for row in rows])
    low, high = bootstrap(gain)
    points = f"{gain.mean() * 100:+.1f} points [{low * 100:+.1f}, {high * 100:+.1f}]"
    print(f"Gain over the prototype's method: {points}")

    if args.save:
        result = {"split": args.split, "questions": len(rows), "papers": len(examples)}
        result["gain"] = {
            "mean": round(float(gain.mean()), 3),
            "ci": [round(low, 3), round(high, 3)],
        }
        RESULTS.write_text(json.dumps(result | {"scores": summary}, indent=1) + "\n")


if __name__ == "__main__":
    main()
