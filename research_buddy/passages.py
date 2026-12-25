"""Cut pages into passages made of whole sentences."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field, replace

from .document import Paper, Section
from .headings import is_searchable
from .words import count_words

TARGET_CHARS = 400
MAX_SENTENCE_CHARS = 600  # longer "sentences" are tables and lists of names
SHORT_WORDS = 4

# A full stop after one of these does not end the sentence. Neither does the one in "2.1. Data".
ABBREVIATION = re.compile(
    r"(?:\b(?:al|e\.g|i\.e|etc|cf|vs|esp|figs?|eqs?|secs?|sect|tab|refs?|resp|approx|dr|prof|mr|ms"
    r"|mrs|st|vol|pp|w\.r\.t|i\.i\.d)|\b[A-Z]|^\s*\d+(?:\.\d+)*)\.$",
    re.I,
)
BOUNDARY = re.compile(
    r"(?<=[.!?])[\"”’)\]]*[^\S\n]+(?=\S)"  # the end of a sentence
    r"|(?<=[。！？])"
    r"|\s*[•▪‣]\s*|\s*\n\s*"  # a bullet or a new line
)
GOES_ON = re.compile(r"[a-z]{2}|a ")  # the page starts in the middle of a sentence
CLOSERS = '"”’)]'
OPENERS = '"“‘(['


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
    before: str = ""  # the start of the first sentence, if that is on the page before
    after: str = ""  # the end of the last sentence, if that is on the next page

    @property
    def start(self) -> int:
        return self.sentences[0].start

    @property
    def end(self) -> int:
        return self.sentences[-1].end

    @property
    def text(self) -> str:
        return self.page_text[self.start : self.end].replace("\n", " ")

    @property
    def full_text(self) -> str:
        """Also the parts of its first and last sentence that are on other pages."""
        return join(self.before, self.text, self.after)


def join(*parts: str) -> str:
    """Put a sentence back together that a page break has cut in two."""
    text = ""
    for part in filter(None, parts):
        text += part if not text or text.endswith("-") else f" {part}"
    return text


def split_sentences(text: str, base: int = 0) -> list[Sentence]:
    """Cut text into sentences. `base` is where `text` starts on its page."""
    spans: list[tuple[int, int]] = []
    paragraph = 0  # how many of the spans belong to finished paragraphs
    start = 0
    for boundary in [*BOUNDARY.finditer(text), None]:
        end = boundary.start() if boundary else len(text)
        if boundary and _is_false_end(text, start, boundary):
            continue
        if boundary:  # closing quotes and brackets belong to the sentence they close
            end += len(boundary.group()) - len(boundary.group().lstrip(CLOSERS))
        piece = text[start:end]
        if piece.strip():
            start += len(piece) - len(piece.lstrip())
            spans += _cut_if_huge(text, start, start + len(piece.strip()))
        if not boundary or "\n" in boundary.group() or boundary.group().strip(CLOSERS + " "):
            spans[paragraph:] = _join_short(text, spans[paragraph:])
            paragraph = len(spans)
        start = boundary.end() if boundary else end
    return [Sentence(text[a:b], base + a, base + b) for a, b in spans]


def _is_false_end(text: str, start: int, boundary: re.Match[str]) -> bool:
    """Is this full stop part of an abbreviation, or followed by a lower-case letter?"""
    if text[max(0, boundary.start() - 1)] not in ".!?" or "\n" in boundary.group():
        return False
    if boundary.group().strip(CLOSERS + " "):  # a bullet
        return False
    following = text[boundary.end() :].lstrip(OPENERS)[:1]
    return following.islower() or bool(ABBREVIATION.search(text[start : boundary.start()]))


def _join_short(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """ "We used Adam." says little on its own, so keep it with the sentence after it."""
    joined: list[tuple[int, int]] = []
    for i, (start, end) in enumerate(spans):
        is_last = i == len(spans) - 1
        if joined and (_is_short(text, *joined[-1]) or (is_last and _is_short(text, start, end))):
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return joined


def _is_short(text: str, start: int, end: int) -> bool:
    return count_words(text[start:end]) < SHORT_WORDS


def _cut_if_huge(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans = []
    while end - start > MAX_SENTENCE_CHARS:
        window = text[start : start + MAX_SENTENCE_CHARS]
        at = max(window.rfind("; "), window.rfind(", "))
        if at < MAX_SENTENCE_CHARS // 2:
            at = window.rfind(" ")
        cut = start + (at + 1 if at > 0 else MAX_SENTENCE_CHARS)
        spans.append((start, cut - (text[cut - 1] == " ")))
        start = cut + (text[cut : cut + 1] == " ")
    return [*spans, (start, end)]


def split_paper(paper: Paper, target: int = TARGET_CHARS) -> list[Passage]:
    """Group sentences into passages that never cross a page or a section.

    The reference list is left out. There is no overlap between passages because it lowered
    the evaluation score: repeated text uses up room that another passage could have had.
    """
    passages: list[Passage] = []
    for page in paper.pages:
        sections = page.sections
        if not sections or sections[0].start > 0:
            sections = [Section("", 0, 0), *sections]
        ends = [section.start for section in sections[1:]] + [len(page.text)]
        for section, end in zip(sections, ends, strict=True):
            if not is_searchable(section.title):
                continue
            sentences = split_sentences(page.text[section.body : end], base=section.body)
            for group in _group(sentences, target):
                passages.append(
                    Passage(paper.name, page.number, section.title, tuple(group), page.text)
                )
    return _join_pages(passages)


def _join_pages(passages: list[Passage]) -> list[Passage]:
    """Give both halves of a sentence that a page break cuts in two the other half as well."""
    joined = list(passages)
    for i, (this, following) in enumerate(itertools.pairwise(passages)):
        if (
            following.page == this.page + 1
            and this.end == len(this.page_text)
            and this.page_text[-1] not in ".!?:"
            and following.start == 0
            and GOES_ON.match(following.page_text)
        ):
            first, second = this.sentences[-1].text, following.sentences[0].text
            joined[i] = replace(joined[i], after=second.replace("\n", " "))
            joined[i + 1] = replace(following, before=first.replace("\n", " "))
    return joined


def _group(sentences: list[Sentence], target: int) -> list[list[Sentence]]:
    groups: list[list[Sentence]] = []
    for sentence in sentences:
        if groups and sentence.end - groups[-1][0].start <= target:
            groups[-1].append(sentence)
        else:
            groups.append([sentence])
    return groups
