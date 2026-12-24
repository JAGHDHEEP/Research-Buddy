import io
import zipfile

import pypdfium2 as pdfium
import pytest

from research_buddy.document import UnreadableFile, clean_pages, load


def text_of(raw):
    return clean_pages([raw])[0].text


def test_words_split_across_lines_are_joined():
    assert text_of("a neural transla-\r\ntion model") == "a neural translation model"


def test_real_hyphens_survive_a_line_break():
    # "fine-tuned" is spelled with a hyphen elsewhere in the paper, so it keeps it here too.
    assert text_of("A fine-tuned model. We fine-\r\ntuned it.").endswith("We fine-tuned it.")


def test_headers_and_page_numbers_are_dropped():
    pages = clean_pages(
        [
            f"Journal of Tests {n}\nBody text {word}.\n{n}"
            for n, word in enumerate(["one", "two", "three"], start=1)
        ]
    )
    assert [page.text for page in pages] == ["Body text one.", "Body text two.", "Body text three."]


def test_numbered_headings_must_follow_on():
    page = clean_pages(
        ["1 Introduction\nText.\n1.1 Data\nText.\n7 Layers\nText.\n2 Method\nText."]
    )[0]
    assert [title for _, title in page.sections] == ["Introduction", "Data", "Method"]


def test_sections_carry_over_to_the_next_page():
    pages = clean_pages(["References\n[1] A paper.", "[2] Another paper."])
    assert pages[1].sections == [(0, "References")]


def test_chart_numbers_are_dropped():
    assert text_of("0 5 10 15 20 25 30 cost\nAdam wins.") == "cost Adam wins."


def test_a_page_may_start_with_an_invisible_character():
    assert text_of("\x01 Hello there.") == "Hello there."


def test_every_character_knows_its_place_in_the_pdf(bert):
    """If this drifts, highlights land on the wrong words."""
    pdf = pdfium.PdfDocument(bert.pdf)
    for page, pdf_page in zip(bert.pages, pdf, strict=True):
        text_page = pdf_page.get_textpage()
        assert len(page.raw_index) == len(page.text)
        for char, raw in zip(page.text, page.raw_index, strict=True):
            if not char.isspace() and char != "-":
                assert chr(pdfium.raw.FPDFText_GetUnicode(text_page, raw)) == char


def test_reads_word_files():
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in ("Results", "It works."))
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("word/document.xml", f'<w:document xmlns:w="{w}">{body}</w:document>')
    page = load("a.docx", file.getvalue()).pages[0]
    assert page.text == "Results\nIt works."
    assert page.sections == [(0, "Results")]


@pytest.mark.parametrize("name", ["a.pdf", "a.docx", "a.txt", "a.xlsx"])
def test_unusable_files_are_named_in_the_message(name):
    with pytest.raises(UnreadableFile, match=name):
        load(name, b"" if name == "a.txt" else b"junk")
