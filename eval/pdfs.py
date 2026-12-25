"""Test the whole path, from a real PDF to the evidence.

    python -m eval.pdfs                       # 100 papers of the test split
    python -m eval.pdfs --split dev --papers 50

eval/run.py uses QASPER's own clean text, so it cannot see mistakes made while reading a PDF.
QASPER's papers are on arXiv, so this script takes the same questions to the real files.
They download once into eval/.cache/pdf/, one every three seconds, as arXiv asks.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from research_buddy.document import Paper, UnreadableFile, load
from research_buddy.embed import Embedder
from research_buddy.search import CONTEXT_CHARS, Index

from .baseline import split_with_offsets
from .metrics import show, summarise, take
from .qasper import CACHE, load_raw

RESULTS = Path(__file__).parent / "results-pdf.json"
# QASPER replaces citations, formulas and references to figures with these.
PLACEHOLDER = re.compile(r"\b(?:BIBREF|INLINEFORM|DISPLAYFORM|FIGREF|TABREF|SECREF|UID)\d+")
MIN_LETTERS = 15  # shorter pieces between two placeholders could match anywhere

PROTOTYPE = "Prototype's method: 800-character chunks, embeddings only"
OURS = "Research Buddy"


def fetch(paper_id: str) -> bytes | None:
    path = CACHE / "pdf" / f"{paper_id}.pdf"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://export.arxiv.org/pdf/{paper_id}"
        request = urllib.request.Request(url, headers={"User-Agent": "research-buddy-eval"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
        except urllib.error.URLError:
            return None
        time.sleep(3)
    return path.read_bytes()


class Letters:
    """A paper as one string of letters and digits, so that layout does not matter."""

    def __init__(self, paper: Paper):
        self.start: dict[int, np.ndarray] = {}  # page -> letters before each character
        parts, total = [], 0
        for page in paper.pages:
            is_letter = np.array([char.isalnum() for char in page.text] + [False], dtype=int)
            self.start[page.number] = total + np.concatenate([[0], np.cumsum(is_letter[:-1])])
            parts.append("".join(char for char in page.text if char.isalnum()).lower())
            total += len(parts[-1])
        self.text = "".join(parts)

    def mark(self, spans: list[tuple[int, int, int]]) -> np.ndarray:
        marked = np.zeros(len(self.text), dtype=bool)
        for page, start, end in spans:
            marked[self.start[page][start] : self.start[page][end]] = True
        return marked

    def find(self, sentence: str) -> tuple[list[tuple[int, int]], int]:
        """Where the pieces of a sentence are, and how many letters it has in total."""
        found, total = [], 0
        for piece in PLACEHOLDER.split(sentence):
            wanted = "".join(char for char in piece if char.isalnum()).lower()
            if len(wanted) < MIN_LETTERS:
                continue
            total += len(wanted)
            if (at := self.text.find(wanted)) >= 0:
                found.append((at, at + len(wanted)))
        return found, total


def share(marked: np.ndarray, gold: list[tuple[list[tuple[int, int]], int]]) -> float:
    """Evidence letters that are marked, for the best-matching annotator."""
    return max(sum(int(marked[a:b].sum()) for a, b in found) / total for found, total in gold)


def evaluate(paper: Paper, qas: list[dict], embedder: Embedder) -> list[dict]:
    letters = Letters(paper)
    index = Index([paper], embedder)
    searched = letters.mark([(p.page, p.start, p.end) for p in index.passages])
    old = [(p.number, a, b) for p in paper.pages for a, b in split_with_offsets(p.text)]
    texts = {page.number: page.text for page in paper.pages}
    old_vectors = embedder.embed([texts[page][a:b] for page, a, b in old])
    rows = []
    for qa in qas:
        gold = []
        for answer in qa["answers"]:
            evidence = answer["answer"]["highlighted_evidence"]
            parts = [letters.find(s) for s in evidence if not s.startswith("FLOAT SELECTED")]
            if total := sum(count for _, count in parts):
                gold.append(([span for found, _ in parts for span in found], total))
        if not gold:
            continue
        hits = index.search(qa["question"])
        order = np.argsort(-(old_vectors @ embedder.embed([qa["question"]])[0]), kind="stable")
        ours = [(h.passage.page, h.passage.start, h.passage.end) for h in hits]
        rows.append(
            {
                "In the text read from the PDF": share(np.ones(len(letters.text), bool), gold),
                "In the part that is searched": share(searched, gold),
                PROTOTYPE: share(letters.mark(take(order, old, CONTEXT_CHARS)), gold),
                OURS: share(letters.mark(ours), gold),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--papers", type=int, default=100)
    parser.add_argument("--save", action="store_true", help=f"write {RESULTS.name}")
    args = parser.parse_args()

    raw = load_raw(args.split)
    ids = sorted(raw)
    random.Random(0).shuffle(ids)
    embedder = Embedder()
    rows, papers, read = [], [], 0
    for paper_id in ids[: args.papers]:
        try:
            paper = load(f"{paper_id}.pdf", fetch(paper_id) or b"")
        except UnreadableFile as error:
            print(f"skipped: {error}")
            continue
        read += 1
        new = evaluate(paper, raw[paper_id]["qas"], embedder)
        rows += new
        papers += [paper_id] * len(new)

    print(f"QASPER {args.split}, real PDFs: {len(rows)} questions about {read} papers\n")
    scores = {name: summarise([row[name] for row in rows], papers) for name in rows[0]}
    for name, result in scores.items():
        show(name, result)
    if args.save:
        result = {"split": args.split, "questions": len(rows), "papers": read, "scores": scores}
        RESULTS.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
