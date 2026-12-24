"""QASPER: real questions about real NLP papers, with the evidence marked by hand.

Dasigi et al., NAACL 2021 (CC BY 4.0) - https://allenai.org/data/qasper
It downloads once into eval/.cache/ (about 15 MB).
"""

from __future__ import annotations

import io
import json
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from research_buddy.document import Page, Paper

CACHE = Path(__file__).parent / ".cache"
BASE = "https://qasper-dataset.s3.us-west-2.amazonaws.com/"
ARCHIVES = {
    "train": ("qasper-train-dev-v0.3.tgz", "qasper-train-v0.3.json"),
    "dev": ("qasper-train-dev-v0.3.tgz", "qasper-dev-v0.3.json"),
    "test": ("qasper-test-and-evaluator-v0.3.tgz", "qasper-test-v0.3.json"),
}

Span = tuple[int, int, int]  # page number, start, end


@dataclass
class Question:
    text: str
    gold: list[list[Span]]  # one list of evidence spans per annotator who found some
    unanswerable: bool  # every annotator said the paper does not answer it


@dataclass
class Example:
    paper: Paper
    questions: list[Question]


def load_split(split: str) -> list[Example]:
    archive, member = ARCHIVES[split]
    path = CACHE / member
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        with urllib.request.urlopen(BASE + archive, timeout=120) as response:
            data = response.read()
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            path.write_bytes(tar.extractfile(member).read())
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [_example(paper_id, entry) for paper_id, entry in raw.items()]


def _example(paper_id: str, entry: dict) -> Example:
    """QASPER has sections but no page numbers, so each section stands in for a page."""
    sections = [("Abstract", [entry["abstract"]])]
    sections += [(s["section_name"] or "", s["paragraphs"]) for s in entry["full_text"]]
    pages = []
    for number, (name, paragraphs) in enumerate(sections, start=1):
        title = name.split(" ::: ")[-1]
        text = "\n".join(p.replace("\n", " ") for p in paragraphs)
        pages.append(Page(number, text, [(0, title)]))
    paper = Paper(paper_id, pages)
    questions = []
    for qa in entry["qas"]:
        answers = [a["answer"] for a in qa["answers"]]
        gold = [spans for a in answers if (spans := _locate(a, pages))]
        questions.append(
            Question(qa["question"].strip(), gold, all(a["unanswerable"] for a in answers))
        )
    return Example(paper, questions)


def _locate(answer: dict, pages: list[Page]) -> list[Span]:
    """Find the highlighted evidence in the text. Tables and figures are not text: skip."""
    spans = []
    for sentence in answer["highlighted_evidence"]:
        needle = sentence.replace("\n", " ").strip()
        if not needle or needle.startswith("FLOAT SELECTED"):
            continue
        for page in pages:
            if (at := page.text.find(needle)) >= 0:
                spans.append((page.number, at, at + len(needle)))
                break
    return spans
