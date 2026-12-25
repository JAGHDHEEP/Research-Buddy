"""Turn an uploaded file into clean pages.

Cleaning a PDF changes its text (line breaks go, hyphenated words are joined), but to
draw a highlight we need to know where each character sat on the page. So every `Page`
keeps `raw_index`: for each character of the clean text, its position in the PDF's own
character list.
"""

from __future__ import annotations

import codecs
import ctypes
import io
import re
import unicodedata
import zipfile
import zlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple
from xml.etree import ElementTree

from .headings import Line, body_style, find_headings
from .words import TH, TO_LETTERS, TT

SUPPORTED = ("pdf", "docx", "txt", "md")

# PDFs mark a word split across two lines with a hyphen or an invisible stand-in for one.
SPLIT_WORD = re.compile(
    r"((?:[^\W\d_]|-)*[^\W\d_])((?:-|\u00ad)\0*\r?\n|[\x02\ufffe]\0*(?:\r?\n)?)([^\W\d_]+)"
)
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
# Axis labels and table cells come out of a PDF as long runs of bare numbers.
NUMBER_RUN = re.compile(r"(?:(?<!\S)[-+\u2212]?\d+(?:\.\d+)?%?(?:\s+|$)){6,}")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
BAD_DATA = (LookupError, ValueError, EOFError, OSError)  # zipfile raises these on broken files
MAX_XML_BYTES = 60_000_000  # a small zip can hold a huge file
# Papers made with one ACM template have control characters in place of some letter pairs.
# Other PDFs can use the same codes for other signs, so the letters around them have to fit.
PAIR_CODES = {"\x80": "ﬁ", "\x82": "ﬀ", "\x8a": TT, "\x8c": TH}
PAIR_CODE = re.compile(r"\x80(?=[a-z\x82\x8a])|(?<=[A-Za-z\x80])[\x82\x8a]|\x8c(?=[a-z\x80])")
SHIFTED_LINE = re.compile(r"[^\r\n]*\x03[^\r\n]*\x03[^\r\n]*")  # \x03 is a space, 29 too low
SURROGATES = re.compile(r"[\ud800-\udbff][\udc00-\udfff]")  # two halves of one character
# TeX prints an accent and a letter on top of each other: "M\u00a8uller". Circumflex and tilde
# are also signs in formulas, so those two only count in the middle of a word.
LOOSE_ACCENT = re.compile(
    r"([\u00b4\u00a8\u02c7\u00b8])(?!s\b)([A-Za-z\u0131])"
    r"|(?<=[A-Za-z]{2})([\u02c6\u02dc])([A-Za-z\u0131])"
    r"|(\u02da)([Aa])"
)
COMBINING = {
    "\u00b4": "\u0301",
    "\u00a8": "\u0308",
    "\u02c7": "\u030c",
    "\u00b8": "\u0327",
    "\u02c6": "\u0302",
    "\u02dc": "\u0303",
    "\u02da": "\u030a",
}
# A word split across two pages, with the page number stuck to its first half.
PAGE_NUMBER_IN_WORD = re.compile(r"[\x02\ufffe](\d{0,4})(?=\s*\Z)")
ARXIV_STAMP = re.compile(r"arXiv:\d{4}\.\d{4,5}v\d+\s+\[[\w.-]+\]\s+\d{1,2} \w{3} \d{4}")
MIN_FULL_LINE = 20  # characters
GONE = "\0"  # takes the place of a removed character, so that offsets stay the same


class UnreadableFile(ValueError):
    """The file cannot be used. The message is written for the person who uploaded it."""


class Section(NamedTuple):
    """Offsets are positions in the page's text."""

    title: str
    start: int  # where the heading starts
    body: int  # where the text under the heading starts


@dataclass
class Page:
    number: int  # 0 when the file has no fixed pages
    text: str
    sections: list[Section] = field(default_factory=list)
    raw_index: list[int] = field(default_factory=list)  # empty unless this came from a PDF

    def section_at(self, offset: int) -> str:
        return next((s.title for s in reversed(self.sections) if s.start <= offset), "")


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
        paper = Paper(name, clean_pages([_read_text(name, data, is_markdown=kind == "md")]))
    else:
        raise UnreadableFile(f"{name}: only {', '.join(SUPPORTED)} files are supported.")
    if not any(page.text for page in paper.pages):
        raise UnreadableFile(
            f"{name} has no text in it. If it is a scan, run it through an OCR tool first."
        )
    if not paper.pdf:
        paper.pages[0].number = 0  # Word and text files have no fixed pages to point at
    return paper


@dataclass
class RawPage:
    """What a file says, before cleaning. The dictionaries are keyed by where a line starts."""

    text: str
    fonts: dict[int, tuple[str, float, bool]] = field(default_factory=dict)
    titles: dict[int, str] = field(default_factory=dict)


def _read_pdf(name: str, data: bytes) -> list[Page]:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as error:
        raise UnreadableFile(f"{name} is damaged or password protected.") from error
    try:
        raw_pages = []
        for number in range(len(pdf)):
            try:
                text_page = pdf[number].get_textpage()
            except pdfium.PdfiumError:  # one broken page should not cost the other pages
                raw_pages.append(RawPage(""))
                continue
            # Read one character at a time. get_text_range() is simpler but drops a character
            # on some pages, and then every highlight after it would be in the wrong place.
            get = pdfium.raw.FPDFText_GetUnicode
            text = "".join(chr(get(text_page, i)) for i in range(text_page.count_chars()))
            text = SURROGATES.sub(_join_surrogates, text)
            text = SHIFTED_LINE.sub(_shift_back, text)
            fonts = {
                line.start(): _font(text_page, line.start(), line.group())
                for line in re.finditer(r"[^\r\n]+", text)
                if line.group().strip()
            }
            raw_pages.append(RawPage(text, fonts))
        return clean_pages(raw_pages, _bookmarks(pdf), keep_index=True)
    finally:
        pdf.close()


def _join_surrogates(pair: re.Match[str]) -> str:
    return pair.group().encode("utf-16", "surrogatepass").decode("utf-16") + GONE


def _join_accent(match: re.Match[str]) -> str:
    accent, letter = filter(None, match.groups())
    letter = "i" if letter == "\u0131" else letter
    joined = unicodedata.normalize("NFC", letter + COMBINING[accent])
    return GONE + joined if len(joined) == 1 else match.group()


def _shift_back(line: re.Match[str]) -> str:
    """Figures often use fonts whose codes are 29 too low: "7KLQN" is "Think"."""
    return "".join(
        chr(ord(char) + 29) if char != " " and char < "b" else char for char in line.group()
    )


def _font(text_page, start: int, line: str) -> tuple[str, float, bool]:
    """The font name and size in the middle of a line, and whether its two ends match."""
    import pypdfium2.raw as raw

    def name(index: int) -> str:
        buffer = ctypes.create_string_buffer(128)
        raw.FPDFText_GetFontInfo(text_page, index, buffer, 128, None)
        return buffer.value.decode("utf-8", errors="replace")

    def size(index: int) -> float:
        # It can be stored in the font, in the page's transformation, or half in each.
        matrix = raw.FS_MATRIX()
        raw.FPDFText_GetMatrix(text_page, index, matrix)
        return raw.FPDFText_GetFontSize(text_page, index) * max(abs(matrix.a), abs(matrix.b))

    visible = [start + i for i, char in enumerate(line) if not char.isspace()]
    end = len(visible) - 1
    samples = {visible[end * i // 4] for i in range(5)}
    largest = max(size(index) for index in samples)  # so that a subscript does not count
    return name(visible[end // 2]), round(largest, 1), name(visible[0]) == name(visible[end])


def _bookmarks(pdf) -> list[tuple[int, str]]:
    """The PDF's own table of contents, as (page index, title)."""
    import pypdfium2 as pdfium

    found = []
    try:
        for bookmark in pdf.get_toc(max_depth=4):
            target = bookmark.get_dest()
            page = target.get_index() if target else None
            if page is not None:
                found.append((page, bookmark.get_title()))
    except (pdfium.PdfiumError, ValueError):
        pass  # headings can still be found from the text
    return found


def _read_docx(name: str, data: bytes) -> RawPage:
    """A .docx is a zip of XML, so the standard library is enough to read the text."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if any(file.file_size > MAX_XML_BYTES for file in _xml_files(archive)):
                raise UnreadableFile(f"{name} is too large to read.")
            root = ElementTree.fromstring(archive.read("word/document.xml"))
            headings = _heading_styles(archive)
    except UnreadableFile:
        raise
    except (RuntimeError, NotImplementedError) as error:
        raise UnreadableFile(f"{name} is password protected.") from error
    except (zipfile.BadZipFile, zlib.error, ElementTree.ParseError, *BAD_DATA) as error:
        raise UnreadableFile(f"{name} is damaged or is not a real .docx file.") from error
    page = RawPage("")
    for paragraph in root.iter(f"{W}p"):
        text = " ".join("".join(_word_text(paragraph)).split())
        style = paragraph.find(f"{W}pPr/{W}pStyle")
        if text and style is not None and style.get(f"{W}val") in headings:
            page.titles[len(page.text)] = text
        page.text += text + "\n\n"
    return page


def _xml_files(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    wanted = ("word/document.xml", "word/styles.xml")
    return [file for file in archive.infolist() if file.filename in wanted]


def _heading_styles(archive: zipfile.ZipFile) -> set[str]:
    """Style ids are translated ("berschrift1" in German), but the names behind them are not."""
    if "word/styles.xml" not in archive.namelist():
        return set()
    root = ElementTree.fromstring(archive.read("word/styles.xml"))
    return {
        style.get(f"{W}styleId", "")
        for style in root.iter(f"{W}style")
        if (label := style.find(f"{W}name")) is not None
        and label.get(f"{W}val", "").lower().startswith("heading")
    }


def _word_text(node: ElementTree.Element) -> Iterator[str]:
    for child in node:
        if child.tag == f"{W}t":
            yield child.text or ""
        elif child.tag in (f"{W}tab", f"{W}br", f"{W}cr"):
            yield " "
        elif child.tag == f"{W}noBreakHyphen":
            yield "-"
        elif child.tag != f"{W}p":  # text boxes hold paragraphs, which get their own turn
            yield from _word_text(child)


def _read_text(name: str, data: bytes, is_markdown: bool) -> RawPage:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = data.decode("utf-16", errors="replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:  # older Windows programs
            text = data.decode("cp1252", errors="replace")
    if "\0" in text:
        raise UnreadableFile(f"{name} is not a text file.")
    page = RawPage(text)
    if is_markdown:
        page.text = re.sub(r"(?m)^(\s*)[-*+](?=\s)", r"\1•", text)
        titles = re.compile(r"(?m)^#{1,6}[ \t]+(.*?\S)[ \t]*#*[ \t]*$")
        page.titles = {line.start(): line[1] for line in titles.finditer(page.text)}
        page.text = titles.sub(
            lambda line: (
                GONE * (line.start(1) - line.start()) + line[1] + GONE * (line.end() - line.end(1))
            ),
            page.text,
        )
    return page


def clean_pages(
    raw_pages: list[RawPage],
    bookmarks: list[tuple[int, str]] | None = None,
    keep_index: bool = False,
) -> list[Page]:
    """Drop running headers and page numbers, find headings, and join wrapped lines."""
    words = {word for raw in raw_pages for word in WORD.findall(raw.text.lower())}
    split = [_lines(raw, words) for raw in raw_pages]
    furniture = _repeated_lines(split)
    split = [
        [
            line
            for position, line in enumerate(lines)
            if 2 <= position < len(lines) - 2
            or not (_shape(line.text) in furniture or line.text.strip().isdigit())
        ]
        for lines in split
    ]
    body = body_style(split)
    split = [_let_sentences_finish(lines, *body) for lines in split]
    headings = find_headings(split, bookmarks or [])
    pages = []
    current = ""
    for p, lines in enumerate(split):
        chars: list[str] = []
        index: list[int] = []
        sections = [Section(current, 0, 0)] if current else []
        heading_ends = -1
        last_font, last_size = "", 0.0
        for n, line in enumerate(lines):
            if heading := headings.get((p, n)):
                current = heading.title
                heading_ends = n + heading.lines - 1
                _new_paragraph(chars, index, line.start)
                sections.append(Section(current, len(chars), len(chars)))
            # Lines shorter than this can be part of an equation.
            if n > heading_ends and len(line.text) >= MIN_FULL_LINE:
                if last_size and abs(line.size - last_size) > 0.06 * last_size:
                    _new_paragraph(chars, index, line.start)  # a caption, a footnote or a table
                if p == 0 and not current and last_font and line.font != last_font:
                    _new_paragraph(chars, index, line.start)  # from the addresses to the abstract
                last_font, last_size = line.font, line.size
            _append_line(chars, index, line)
            if n == heading_ends:
                _new_paragraph(chars, index, line.start)
                sections[-1] = sections[-1]._replace(body=len(chars))
        while chars and chars[-1].isspace():
            chars.pop()
            index.pop()
        pages.append(Page(p + 1, "".join(chars), sections, index if keep_index else []))
    return pages


def _mend_split_words(raw: str, words: set[str]) -> str:
    """Rejoin words split across lines, without changing the length of the text.

    "transla-/tion" should lose its hyphen but "fine-/tuned" should keep it. The rest of
    the paper usually shows which spelling is right.
    """

    def mend(match: re.Match[str]) -> str:
        before, mark, after = match.groups()
        in_compound = "-" in before or raw[match.end() : match.end() + 1] == "-"
        hyphenated = f"{before}-{after}".lower()
        joined = f"{before.rsplit('-', 1)[-1]}{after}".lower()
        keep = after[0].isupper() or (joined not in words and (hyphenated in words or in_compound))
        return before + ("-" if keep else GONE) + GONE * (len(mark) - 1) + after

    return SPLIT_WORD.sub(mend, raw)


def _drop_number_runs(raw: str) -> str:
    """Blank out the numbers of charts and tables, which make no sense as a quote."""
    return NUMBER_RUN.sub(lambda match: re.sub(r"[^\r\n]", GONE, match.group()), raw)


def _lines(raw: RawPage, words: set[str]) -> list[Line]:
    # The stamp on the side of arXiv papers can be in the middle of a line, even of a word.
    text = ARXIV_STAMP.sub(lambda stamp: GONE * len(stamp.group()), raw.text)
    text = PAIR_CODE.sub(lambda code: PAIR_CODES[code.group()], text)
    text = LOOSE_ACCENT.sub(_join_accent, text)
    text = PAGE_NUMBER_IN_WORD.sub(lambda match: "-" + GONE * len(match[1]), text)
    text = _drop_number_runs(_mend_split_words(text, words))
    return [
        Line(
            match.start(),
            match.group(),
            *raw.fonts.get(match.start(), ("", 0, True)),
            title=raw.titles.get(match.start(), ""),
        )
        for match in re.finditer(r"[^\r\n]+|(?<=\n)\r?\n", text)
        if not ARXIV_STAMP.fullmatch(raw.text[match.start() : match.end()].strip())
    ]


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _repeated_lines(pages: list[list[Line]]) -> set[str]:
    """Lines at the top or bottom of at least three pages are headers or footers."""
    seen: Counter[str] = Counter()
    for lines in pages:
        seen.update({_shape(line.text) for line in lines[:2] + lines[-2:] if line.text.strip()})
    return {shape for shape, count in seen.items() if count >= 3}


def _let_sentences_finish(lines: list[Line], body_font: str, body_size: float) -> list[Line]:
    """Move small print that cuts a sentence in half to the end of that stretch of text.

    A PDF lists its text from top to bottom, column by column. So a sentence that continues
    in the next column has the footnotes, or a figure's caption, in the middle of it.
    """
    out: list[Line] = []
    waiting: list[Line] = []  # small print that has to go somewhere further down
    n = 0
    while n < len(lines):
        end = n
        while end < len(lines) and _is_other_size(lines[end], body_size):
            end += 1
        block, following = lines[n:end], lines[end : end + 1]
        if block:
            is_full_text = any(len(line.text) >= MIN_FULL_LINE for line in block)
            cuts_sentence = following and out and _continues(out[-1].text, following[0].text)
            if is_full_text and cuts_sentence:
                waiting += block
            else:
                out += [*waiting, *block]
                waiting = []
            n = end
        else:
            line = lines[n]
            if waiting and line.font != body_font and not _continues(out[-1].text, line.text):
                out += waiting  # this may be a heading, and the small print belongs above it
                waiting = []
            out.append(line)
            n += 1
    return out + waiting


def _is_other_size(line: Line, body_size: float) -> bool:
    return bool(body_size and line.size) and abs(line.size - body_size) > 0.06 * body_size


def _continues(text: str, following: str) -> bool:
    return text.rstrip()[-1:] not in {*".!?:", ""} and following.lstrip()[:1].islower()


def _new_paragraph(chars: list[str], index: list[int], at: int) -> None:
    if chars and chars[-1] != "\n":
        chars.append("\n")
        index.append(at)


def _append_line(chars: list[str], index: list[int], line: Line) -> None:
    """Add one line to the page, deciding what replaces the line break before it."""
    body = line.text.strip()
    if not body.strip(GONE):  # a blank line is a paragraph break
        _new_paragraph(chars, index, line.start)
        return
    offset = line.start + (len(line.text) - len(line.text.lstrip()))
    if chars and not chars[-1].isspace():
        chars.append(" ")
        index.append(offset)
    for i, char in enumerate(body):
        if char.isspace():
            if not chars or chars[-1].isspace():
                continue
            char = " "
        for letter in char.translate(TO_LETTERS):
            if letter.isprintable():  # GONE is not
                chars.append(letter)
                index.append(offset + i)
