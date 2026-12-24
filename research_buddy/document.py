"""Turn an uploaded file into clean pages.

Cleaning a PDF changes its text (line breaks go, hyphenated words are joined), but to
draw a highlight we need to know where each character sat on the page. So every `Page`
keeps `raw_index`: for each character of the clean text, its position in the PDF's own
character list.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from xml.etree import ElementTree

SUPPORTED = ("pdf", "docx", "txt", "md")

# Headings that start a new section even without a number in front of them.
NAMED_HEADINGS = (
    "abstract|introduction|background|related work|method|methods|methodology|approach|"
    "model|data|dataset|datasets|experiments|experimental setup|results|evaluation|analysis|"
    "discussion|limitations|ethical considerations|conclusion|conclusions|"
    "conclusion and future work|future work|acknowledgements|acknowledgments|"
    "references|bibliography|appendix"
)
NAMED = re.compile(rf"^(?:{NAMED_HEADINGS})$", re.I)
NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([A-Z][^.!?]{2,70})$")
APPENDIX = re.compile(r"^([A-Z](?:\.\d{1,2}){0,2})\.?\s+([A-Z][a-z][^.!?]{2,60})$")
# PDFs mark a word split across two lines with a hyphen or an invisible stand-in for one.
SPLIT_WORD = re.compile(
    r"([A-Za-z-]*[A-Za-z])((?:-|\u00ad)\r?\n|[\x02\ufffe](?:\r?\n)?)([A-Za-z]+)"
)
WORD = re.compile(r"[a-z]+(?:-[a-z]+)*")
# Axis labels and table cells come out of a PDF as long runs of bare numbers.
NUMBER_RUN = re.compile(r"(?:(?<!\S)[-+\u2212]?\d+(?:\.\d+)?%?(?:\s+|$)){6,}")
GONE = "\0"  # takes the place of a removed character, so that offsets stay the same


class UnreadableFile(ValueError):
    """The file cannot be used. The message is written for the person who uploaded it."""


@dataclass
class Page:
    number: int
    text: str
    sections: list[tuple[int, str]] = field(default_factory=list)  # (start offset, title)
    raw_index: list[int] = field(default_factory=list)  # empty unless this came from a PDF


@dataclass
class Paper:
    name: str
    pages: list[Page]
    pdf: bytes | None = None


def load(name: str, data: bytes) -> Paper:
    """Read a PDF, Word or text file."""
    kind = name.rsplit(".", 1)[-1].lower()
    if kind == "pdf":
        paper = Paper(name, _read_pdf(name, data), pdf=data)
    elif kind == "docx":
        paper = Paper(name, clean_pages([_read_docx(name, data)]))
    elif kind in ("txt", "md"):
        paper = Paper(name, clean_pages([data.decode("utf-8", errors="replace")]))
    else:
        raise UnreadableFile(f"{name}: only {', '.join(SUPPORTED)} files are supported.")
    if not any(page.text for page in paper.pages):
        raise UnreadableFile(
            f"{name} has no text in it. If it is a scan, run it through an OCR tool first."
        )
    return paper


def _read_pdf(name: str, data: bytes) -> list[Page]:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as error:
        raise UnreadableFile(f"{name} is damaged or password protected.") from error
    try:
        raw_pages = []
        for page in pdf:
            text_page = page.get_textpage()
            # Read one character at a time. get_text_range() is simpler but drops a character
            # on some pages, and then every highlight after it would be in the wrong place.
            raw_pages.append(
                "".join(
                    chr(pdfium.raw.FPDFText_GetUnicode(text_page, i))
                    for i in range(text_page.count_chars())
                )
            )
        return clean_pages(raw_pages, keep_index=True)
    finally:
        pdf.close()


def _read_docx(name: str, data: bytes) -> str:
    """A .docx is a zip of XML, so the standard library is enough to read the text."""
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as error:
        raise UnreadableFile(f"{name} is damaged or is not a real .docx file.") from error
    paragraphs = []
    for paragraph in root.iter(f"{w}p"):
        paragraphs.append("".join(node.text or "" for node in paragraph.iter(f"{w}t")))
    return "\n\n".join(paragraphs)


def clean_pages(raw_pages: list[str], keep_index: bool = False) -> list[Page]:
    """Drop running headers and page numbers, find headings, and join wrapped lines."""
    words = {word for raw in raw_pages for word in WORD.findall(raw.lower())}
    split = [_lines(_drop_number_runs(_mend_split_words(raw, words))) for raw in raw_pages]
    furniture = _repeated_lines(split)
    pages, last_number = [], (0,)
    current = ""
    for number, lines in enumerate(split, start=1):
        chars: list[str] = []
        index: list[int] = []
        sections: list[tuple[int, str]] = [(0, current)] if current else []
        for position, (start, line) in enumerate(lines):
            at_edge = position < 2 or position >= len(lines) - 2
            if at_edge and (_shape(line) in furniture or line.strip().isdigit()):
                continue
            heading, last_number = _heading(line, last_number, current)
            if heading:
                current = heading
                sections.append((len(chars), heading))
            _append_line(chars, index, line, start, is_heading=bool(heading))
        while chars and chars[-1].isspace():
            chars.pop()
            index.pop()
        pages.append(Page(number, "".join(chars), sections, index if keep_index else []))
    return pages


def _mend_split_words(raw: str, words: set[str]) -> str:
    """Rejoin words split across lines, without changing the length of the text.

    "transla-/tion" should lose its hyphen but "fine-/tuned" should keep it. The rest of
    the paper usually shows which spelling is right.
    """

    def mend(match: re.Match[str]) -> str:
        before, mark, after = match.groups()
        hyphenated = f"{before}-{after}".lower()
        joined = f"{before.rsplit('-', 1)[-1]}{after}".lower()
        keep = after[0].isupper() or (
            joined not in words and (hyphenated in words or "-" in before)
        )
        return before + ("-" if keep else GONE) + GONE * (len(mark) - 1) + after

    return SPLIT_WORD.sub(mend, raw)


def _drop_number_runs(raw: str) -> str:
    """Blank out the numbers of charts and tables, which make no sense as a quote."""
    return NUMBER_RUN.sub(lambda match: re.sub(r"[^\r\n]", GONE, match.group()), raw)


def _lines(raw: str) -> list[tuple[int, str]]:
    return [(m.start(), m.group()) for m in re.finditer(r"[^\r\n]+|(?<=\n)\r?\n", raw)]


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _repeated_lines(pages: list[list[tuple[int, str]]]) -> set[str]:
    """Lines at the top or bottom of at least three pages are headers or footers."""
    seen: Counter[str] = Counter()
    for lines in pages:
        seen.update({_shape(line) for _, line in lines[:2] + lines[-2:] if line.strip()})
    return {shape for shape, count in seen.items() if count >= 3}


def _heading(line: str, last: tuple[int, ...], current: str) -> tuple[str, tuple[int, ...]]:
    """Return the heading on this line, if there is one.

    A table row such as "3 Layers" also looks like a numbered heading, so a number only
    counts if it can follow the previous one: 2 -> 2.1 or 3, but not 2 -> 7.
    """
    text = line.strip()
    if NAMED.match(text):
        return text.title() if text.isupper() else text, last
    if match := NUMBERED.match(text):
        number = tuple(int(part) for part in match[1].split("."))
        if len(match[2].split()) <= 10 and _follows(number, last):
            return match[2].strip(), number
    if is_reference_section(current) and (match := APPENDIX.match(text)):
        return f"Appendix {match[1]}: {match[2].strip()}", last
    return "", last


def _follows(number: tuple[int, ...], last: tuple[int, ...]) -> bool:
    if number == (*last, 1):
        return True
    depth = len(number)
    return depth <= len(last) and number == (*last[: depth - 1], last[depth - 1] + 1)


def is_reference_section(title: str) -> bool:
    return title.lower() in ("references", "bibliography")


def _append_line(
    chars: list[str], index: list[int], line: str, start: int, is_heading: bool
) -> None:
    """Add one line to the page, deciding what replaces the line break before it."""
    body = line.strip()
    if not body.strip(GONE):  # a blank line is a paragraph break
        if chars and chars[-1] != "\n":
            chars.append("\n")
            index.append(start)
        return
    if is_heading and chars and chars[-1] != "\n":
        chars.append("\n")
        index.append(start)
    offset = start + (len(line) - len(line.lstrip()))
    if chars and not chars[-1].isspace():
        chars.append(" ")
        index.append(offset)
    for i, char in enumerate(body):
        if char.isspace():
            if not chars or chars[-1].isspace():
                continue
            char = " "
        elif not char.isprintable():  # includes GONE
            continue
        chars.append(char)
        index.append(offset + i)
    if is_heading:
        chars.append("\n")
        index.append(offset + len(body) - 1)
