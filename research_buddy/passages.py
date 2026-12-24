"""Cut pages into passages made of whole sentences."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .document import Paper, is_reference_section

TARGET_CHARS = 400

# A full stop after one of these does not end the sentence.
ABBREVIATION = re.compile(
    r"(?:\b(?:al|e\.g|i\.e|etc|cf|vs|fig|figs|eq|eqs|sec|sect|tab|no|resp|approx|dr|prof|mr|ms|mrs)"
    r"|\b[A-Z])\.$",
    re.I,
)
BOUNDARY = re.compile(r"(?<=[.!?])[\"”’)\]]*\s+(?=[\"“‘(\[]?[A-Z0-9])|\s*[•▪‣]\s*|\n+")


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int  # offsets into Page.text
    end: int


@dataclass(frozen=True)
class Passage:
    paper: str
    page: int
    section: str
    sentences: tuple[Sentence, ...]
    page_text: str = field(repr=False)

    @property
    def start(self) -> int:
        return self.sentences[0].start

    @property
    def end(self) -> int:
        return self.sentences[-1].end

    @property
    def text(self) -> str:
        return self.page_text[self.start : self.end].replace("\n", " ")


def split_sentences(text: str, base: int = 0) -> list[Sentence]:
    sentences: list[Sentence] = []
    start = 0
    for boundary in [*BOUNDARY.finditer(text), None]:
        end = boundary.start() if boundary else len(text)
        piece = text[start:end]
        if (
            boundary
            and boundary.group().isspace()
            and "\n" not in boundary.group()
            and ABBREVIATION.search(piece)
        ):
            continue
        # Closing quotes and brackets belong to the sentence they close.
        if boundary:
            end += len(boundary.group()) - len(boundary.group().lstrip('"”’)]'))
        stripped = text[start:end].strip()
        if stripped:
            at = base + start + text[start:end].index(stripped)
            sentences.append(Sentence(stripped, at, at + len(stripped)))
        start = boundary.end() if boundary else end
    return sentences


def split_paper(paper: Paper, target: int = TARGET_CHARS) -> list[Passage]:
    """Group sentences into passages that never cross a page or a section.

    The reference list is left out: it matches many questions by keyword and answers none
    of them. There is no overlap between passages because it lowered the evaluation score:
    the repeated text uses up room that another passage could have had.
    """
    passages: list[Passage] = []
    for page in paper.pages:
        sections = page.sections
        if not sections or sections[0][0] > 0:
            sections = [(0, ""), *sections]
        ends = [start for start, _ in sections[1:]] + [len(page.text)]
        for (start, title), end in zip(sections, ends, strict=True):
            if is_reference_section(title):
                continue
            sentences = split_sentences(page.text[start:end], base=start)
            if sentences and sentences[0].text.endswith(title) and title:
                sentences = sentences[1:]  # the heading itself, e.g. "3.1 Data"
            for group in _group(sentences, target):
                passages.append(Passage(paper.name, page.number, title, tuple(group), page.text))
    return passages


def _group(sentences: list[Sentence], target: int) -> list[list[Sentence]]:
    groups: list[list[Sentence]] = []
    for sentence in sentences:
        if groups and sentence.end - groups[-1][0].start <= target:
            groups[-1].append(sentence)
        else:
            groups.append([sentence])
    return groups
