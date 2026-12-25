"""Find the section headings of a paper.

Sections matter for two reasons: they tell the reader where a sentence comes from, and the
reference list has to be left out of the search. Three sources, best first:

1. Headings the file names itself: PDF bookmarks, Word heading styles, Markdown "#" lines.
2. A line that looks like a heading ("2.1 Data", "IV. RESULTS") and is set in a font that
   stands out from the body text.
3. In plain text, where there are no fonts, only numbers that follow on from each other.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from dataclasses import dataclass

from .words import TO_LETTERS

NAMED_HEADINGS = (
    "abstract|summary|introduction|background|related works?|preliminar(?:y|ies)|"
    "(?:materials and )?methods?|methodology|approach|model|data|datasets?|"
    "experiments?|experimental setup|experimental results|results|results and discussion|"
    "evaluation|analysis|discussion|limitations|ethical considerations|broader impacts?|"
    "conclusions?|(?:conclusions?|discussion) and future work|future work|"
    "acknowledge?ments?|appendix|appendices|supplementary materials?|supporting information"
)
REFERENCES = (
    "(?:bibliographic(?:al)? )?references?(?: and notes| cited)?|bibliography|works cited|"
    "literature cited"
)
NAMED = re.compile(rf"(?:{NAMED_HEADINGS}|{REFERENCES})", re.I)
# These are also the names of table columns, so on their own they need more evidence.
AMBIGUOUS = re.compile(
    r"summary|methods?|approach|model|data|datasets?|experiments?|results|evaluation|analysis",
    re.I,
)
# "Abstract—We propose ..." starts a section without having a line of its own.
RUN_IN_ABSTRACT = re.compile(r"abstract\s*[\u2014\u2013:.-]+\s*(?=\S)", re.I)
ARABIC = re.compile(r"(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+(\S.*)")
ROMAN_BOOKMARK = re.compile(r"^[IVX]{1,5}(?:-[A-Z]\d*)?\.?\s+(?=[A-Z])")  # "IV-B Results"
ROMAN = re.compile(r"([IVX]{1,5})\.\s+(\S.*)")
LETTER = re.compile(r"((?i:appendix)\s+)?([A-Z](?:\.\d{1,2}){0,2})[.:]?\s+(\S.*)")
CONTENTS_LINE = re.compile(
    r"(?:[\dA-Z]{1,2}(?:\.\d{1,2})*\.?\s+)?[A-Z]\S*[a-zA-Z]{2}.*\s(\d{1,3})\s*"
)
REFERENCE_TITLES = re.compile(REFERENCES, re.I)
TITLE_WORD = re.compile(r"[^\W\d_][\w’'-]{2,}")  # labels in figures often have none: "T1 T2 TN"
ADDRESS = re.compile(r"universi|institut|department|school of|college|laborator|hospital|@", re.I)
YEAR = re.compile(r"\b(?:19|20)\d\d[a-z]?\b")
BOLD = re.compile(r"bold|black|heavy|semibold|medi|cmbx|[-.]b$|tb$", re.I)
ITALIC = re.compile(r"ital|obli|cmti|[-.]i$", re.I)


@dataclass
class Line:
    start: int  # offset into the page's raw text
    text: str
    font: str = ""  # empty when the file has no fonts
    size: float = 0
    uniform: bool = True  # the line starts and ends in the same font
    title: str = ""  # set when the file itself says that this line is a heading


@dataclass
class Heading:
    title: str
    lines: int = 1  # how many lines it takes up. 0: the section starts in mid-line.


CONTENTS = "Contents"
Place = tuple[int, int]  # page index, line index


def is_reference_section(title: str) -> bool:
    return bool(REFERENCE_TITLES.fullmatch(title))


def is_searchable(title: str) -> bool:
    """Reference lists and contents match many questions by keyword and answer none of them."""
    return title != CONTENTS and not is_reference_section(title)


def find_headings(
    pages: list[list[Line]], bookmarks: list[tuple[int, str]]
) -> dict[Place, Heading]:
    """Map the place of every heading to its title."""
    named_by_file = _match_bookmarks(pages, bookmarks)
    trust_file = len(named_by_file) >= 3 or any(line.title for page in pages for line in page)
    body = body_style(pages)
    found: dict[Place, Heading] = {}
    current, numbers = "", _Numbering()
    since = 0  # the page where the current section started
    for p, page in enumerate(pages):
        if current.lower() == "abstract" and p - since > 1:  # no abstract is this long
            current = ""
            found[p, 0] = Heading(current, lines=0)
        if is_reference_section(current) and not _looks_like_references(page):
            current = "Appendix"  # its own heading was not recognised
            found[p, 0] = Heading(current, lines=0)
        contents_start = _contents_start(page)
        if current == CONTENTS and contents_start is None:
            current = ""
            found[p, 0] = Heading(current, lines=0)
        skip = 0
        for n, line in enumerate(page):
            if skip:
                skip -= 1
                continue
            heading = Heading(line.title) if line.title else named_by_file.get((p, n))
            if not heading and n == contents_start:
                heading = Heading(CONTENTS, lines=0)
            if not heading and not trust_file and contents_start is None:
                heading = _numbered_or_large_heading(page, n, body, current, numbers)
            heading = heading or _well_known_heading(page, n, body, current)
            if heading:
                is_section_of_appendix = numbers.after_references and (p, n) in named_by_file
                if is_section_of_appendix and (match := LETTER.fullmatch(heading.title)):
                    heading.title = f"Appendix {match[2]}: {match[3]}"
                found[p, n] = heading
                current, since = heading.title, p
                skip = max(0, heading.lines - 1)
                numbers.after_references |= is_reference_section(current)
    return found


def _contents_start(page: list[Line]) -> int | None:
    """Where the list of contents starts: many titles, each with a page number that only grows."""
    rows = [(n, m) for n, line in enumerate(page) if (m := CONTENTS_LINE.fullmatch(line.text))]
    numbers = [int(match[1]) for _, match in rows]
    if len(rows) < 6 or 2 * len(rows) < rows[-1][0] - rows[0][0] or numbers[0] == numbers[-1]:
        return None
    in_order = sum(a <= b for a, b in itertools.pairwise(numbers))
    return rows[0][0] if in_order >= 0.9 * (len(rows) - 1) else None


def _match_bookmarks(
    pages: list[list[Line]], bookmarks: list[tuple[int, str]]
) -> dict[Place, Heading]:
    """Find the line, or the two or three lines, that a bookmark's title was printed on."""
    found: dict[Place, Heading] = {}
    for p, title in bookmarks:
        title = ROMAN_BOOKMARK.sub("", title)
        wanted = {_letters(title), _letters(_without_number(title))} - {""}
        if not wanted or p >= len(pages):
            continue
        for n in range(len(pages[p])):
            count = _lines_that_spell(pages[p], n, wanted)
            if count and (p, n) not in found:
                found[p, n] = Heading(_tidy(title), count)
                break
    return found


def _lines_that_spell(page: list[Line], n: int, wanted: set[str]) -> int:
    text = ""
    for count in (1, 2, 3):
        if n + count > len(page):
            return 0
        text += page[n + count - 1].text
        if wanted & {_letters(text), _letters(_without_number(text))}:
            return count
    return 0


def _well_known_heading(
    page: list[Line], n: int, body: tuple[str, float], current: str
) -> Heading | None:
    line, text = page[n], page[n].text.strip()
    title = _without_number(text)
    if NAMED.fullmatch(title) and _stands_out(line, body):
        numbered = title != text
        if numbered or not AMBIGUOUS.fullmatch(title) or not body[0] or _is_large(line, body):
            return Heading(title.capitalize() if title.isupper() else title)
    if not current and text.lower() == "abstract":
        return Heading("Abstract")
    if REFERENCE_TITLES.fullmatch(title) and _looks_like_references(page[n + 1 :], at_least=300):
        return Heading(title.capitalize())  # set like the text around it, but the list follows
    if not current and RUN_IN_ABSTRACT.match(text):
        return Heading("Abstract", lines=0)
    if not is_reference_section(current) and _starts_reference_list(page, n):
        return Heading("References", lines=0)
    return None


def _numbered_or_large_heading(
    page: list[Line], n: int, body: tuple[str, float], current: str, numbers: _Numbering
) -> Heading | None:
    line, text = page[n], page[n].text.strip()
    if not 3 <= len(text) <= 100 or text[-1] in ".,;:" or not _stands_out(line, body):
        return None
    if not current and ADDRESS.search(text):  # "1 University of ..." under the authors' names
        return None
    has_fonts = bool(body[0])
    title = numbers.accept(text, line, has_fonts)
    if not title:
        is_large_bold = has_fonts and _is_large(line, body) and BOLD.search(line.font)
        if not (is_large_bold and line.uniform and current and _is_title(text)):
            return None
        title = text
    count = 1
    if has_fonts and len(text) >= 25:  # a long heading can continue on the next line
        for following in page[n + 1 : n + 3]:
            more = following.text.strip()
            same_style = (following.font, following.size) == (line.font, line.size)
            if (
                not (same_style and following.uniform)
                or line.font == body[0]
                or _without_number(more) != more
            ):
                break
            title, count = f"{title} {more}", count + 1
    return Heading(_tidy(title), count)


class _Numbering:
    """Remembers the last section number, to tell headings from table rows and lists.

    "3 Layers" can be a heading or a row of a table. It only counts as a heading if 3 can
    come next: 2 -> 2.1 or 3, but not 2 -> 7.
    """

    def __init__(self) -> None:
        self.arabic: tuple[int, ...] = (0,)
        self.roman = 0
        self.letter: tuple[int, ...] = (0,)
        self.after_references = False

    def accept(self, text: str, line: Line, has_fonts: bool) -> str:
        """The title on this line, if its number can come next. Otherwise an empty string."""
        if match := ARABIC.fullmatch(text):
            number = tuple(int(part) for part in match[1].split("."))
            in_a_list = len(number) == 1 and ITALIC.search(line.font)
            if not in_a_list and _is_title(match[2]) and _follows(number, self.arabic, has_fonts):
                self.arabic = number
                return match[2]
        elif (match := ROMAN.fullmatch(text)) and match[2].isupper():
            if 1 <= _roman_value(match[1]) - self.roman <= 1 + has_fonts:
                self.roman = _roman_value(match[1])
                self.letter = (0,)
                return match[2]
        elif match := LETTER.fullmatch(text):
            # "A Survey of ..." is only section A where a section A makes sense.
            expected = match[1] or self.roman or self.after_references
            letter, *rest = match[2].split(".")
            number = (ord(letter) - ord("A") + 1, *map(int, rest))
            if expected and _is_title(match[3]) and _follows(number, self.letter, has_fonts):
                self.letter = number
                is_appendix = match[1] or self.after_references
                return f"Appendix {match[2]}: {match[3]}" if is_appendix else match[3]
        return ""


def _is_title(text: str) -> bool:
    return (
        text[0].isupper()
        and any(TITLE_WORD.fullmatch(word.strip('()"“”:,?')) for word in text.split())
        and len(text.split()) <= 14
        and not re.search(r"[a-z]{2}\. [A-Z]", text)  # "Speed. We found": a bold sentence start
    )


def _follows(number: tuple[int, ...], last: tuple[int, ...], allow_gap: bool) -> bool:
    """`allow_gap` forgives one missed heading. It needs fonts as a second piece of evidence."""
    limit = 2 if allow_gap else 1
    if number[: len(last)] == last:  # one level deeper: 2 -> 2.1
        deeper = number[len(last) :]
        return len(deeper) == 1 and deeper[0] <= limit
    depth = next((i for i, (a, b) in enumerate(zip(number, last, strict=False)) if a != b), None)
    if depth is None:
        return False
    deeper = number[depth + 1 :]
    return 1 <= number[depth] - last[depth] <= limit and (
        not deeper or (allow_gap and deeper == (1,))
    )


def _roman_value(text: str) -> int:
    values = [{"I": 1, "V": 5, "X": 10}[char] for char in text.upper()]
    following = [*values[1:], 0]
    return sum(-a if a < b else a for a, b in zip(values, following, strict=True))


def body_style(pages: list[list[Line]]) -> tuple[str, float]:
    """The font and size that most of the text is set in."""
    seen: Counter[tuple[str, float]] = Counter()
    for page in pages:
        for line in page:
            seen[line.font, line.size] += len(line.text)
    return seen.most_common(1)[0][0] if seen else ("", 0)


def _stands_out(line: Line, body: tuple[str, float]) -> bool:
    if not line.font or not body[0]:
        return True  # nothing to compare
    font, size = body
    return (
        line.text.isupper()
        or line.size > 1.05 * size
        or (line.font != font and line.size > 0.93 * size)
    )


def _is_large(line: Line, body: tuple[str, float]) -> bool:
    return line.size > 1.05 * body[1]


def _starts_reference_list(page: list[Line], n: int) -> bool:
    """Some journals print the list without a heading: [1] ..., [2] ..., [3] ..."""
    if not page[n].text.lstrip().startswith("[1]"):
        return False
    rest = " ".join(line.text for line in page[n:])
    return all(f"[{i}]" in rest for i in (2, 3, 4, 5)) and len(YEAR.findall(rest)) >= 5


def _looks_like_references(lines: list[Line], at_least: int = 0) -> bool:
    """Reference lists name a year in almost every entry. Appendices hardly mention any.

    A text that is too short to tell counts as references, unless it has to have `at_least`
    this many characters.
    """
    text = " ".join(line.text for line in lines)
    if len(text) < 300:
        return len(text) >= at_least
    return 1000 * len(YEAR.findall(text)) / len(text) > 1.5


def _without_number(text: str) -> str:
    text = text.strip()
    for pattern in (ARABIC, ROMAN, LETTER):
        if (match := pattern.fullmatch(text)) and match[pattern.groups][0].isupper():
            return match[pattern.groups]
    return text


def _letters(text: str) -> str:
    return "".join(char for char in text.translate(TO_LETTERS).casefold() if char.isalnum())


def _tidy(title: str) -> str:
    title = _without_number(title) if ARABIC.match(title) else title
    title = re.sub(r"\s+", " ", title.translate(TO_LETTERS))
    return "".join(char for char in title if char.isprintable()).strip()
