import io
import zipfile
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from research_buddy import document
from research_buddy.document import RawPage, UnreadableFile, load
from research_buddy.document import clean_pages as clean
from research_buddy.words import plain


def clean_pages(texts):
    return clean([RawPage(text) for text in texts])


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
    assert [section.title for section in page.sections] == ["Introduction", "Data", "Method"]


def test_sections_carry_over_to_the_next_page():
    pages = clean_pages(["References\n[1] A paper.", "[2] Another paper."])
    assert pages[1].sections[0].title == "References"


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
                there = chr(pdfium.raw.FPDFText_GetUnicode(text_page, raw))
                assert plain(char) in plain(there).replace(
                    "ı", "i"
                )  # the accent is a mark of its own


def test_reads_word_files():
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in ("Results", "It works."))
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("word/document.xml", f'<w:document xmlns:w="{w}">{body}</w:document>')
    page = load("a.docx", file.getvalue()).pages[0]
    assert page.text == "Results\nIt works."
    assert [section.title for section in page.sections] == ["Results"]


@pytest.mark.parametrize("name", ["a.pdf", "a.docx", "a.txt", "a.xlsx"])
def test_unusable_files_are_named_in_the_message(name):
    with pytest.raises(UnreadableFile, match=name):
        load(name, b"" if name == "a.txt" else b"junk")


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def word_file(body, styles=""):
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", f'<w:document xmlns:w="{W}">{body}</w:document>')
        if styles:
            archive.writestr("word/styles.xml", f'<w:styles xmlns:w="{W}">{styles}</w:styles>')
    return file.getvalue()


def test_word_headings_tabs_and_text_boxes():
    # Style ids are translated. This one is from a German copy of Word.
    styles = '<w:style w:styleId="berschrift1"><w:name w:val="heading 1"/></w:style>'
    body = (
        '<w:p><w:pPr><w:pStyle w:val="berschrift1"/></w:pPr>'
        "<w:r><w:t>Our Findings</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>one</w:t><w:tab/><w:t>two</w:t><w:br/><w:t>three</w:t></w:r>"
        "<w:r><w:p><w:r><w:t>In a box.</w:t></w:r></w:p></w:r></w:p>"
    )
    page = load("a.docx", word_file(body, styles)).pages[0]
    assert page.text == "Our Findings\none two three\nIn a box."
    assert [section.title for section in page.sections] == ["Our Findings"]
    assert page.number == 0  # Word files have no fixed pages


def test_a_word_file_that_unpacks_to_something_huge_is_refused(monkeypatch):
    monkeypatch.setattr(document, "MAX_XML_BYTES", 1000)
    with pytest.raises(UnreadableFile, match="too large"):
        load("bomb.docx", word_file("<w:p/>" * 1000))


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_text_files_from_any_program(encoding):
    assert load("a.txt", "Café – naïve".encode(encoding)).pages[0].text == "Café – naïve"


def test_markdown_headings_and_lists():
    page = load("a.md", b"# My Study\nSome text.\n\n## Data ##\n- first\n- second").pages[0]
    assert [section.title for section in page.sections] == ["My Study", "Data"]
    assert "#" not in page.text
    assert "• first • second" in page.text


def test_one_broken_page_does_not_cost_the_others(monkeypatch):
    original = pdfium.PdfPage.get_textpage
    calls = []

    def sometimes(page):
        calls.append(page)
        if len(calls) == 2:
            raise pdfium.PdfiumError("broken page")
        return original(page)

    monkeypatch.setattr(pdfium.PdfPage, "get_textpage", sometimes)
    data = (Path(__file__).parent.parent / "sample" / "bert.pdf").read_bytes()
    pages = load("bert.pdf", data).pages
    assert len(pages) == 16
    assert pages[1].text == ""
    assert len(pages[2].text) > 2000


def test_captions_do_not_run_into_the_text():
    text = "Figure 1: How it all works\nThe rate is computed as d\n-0.5\ntimes the number of steps."
    sizes = {0: 9.0, 27: 10.0, 53: 7.0, 58: 10.0}
    fonts = {start: ("Times", size, True) for start, size in sizes.items()}
    assert clean([RawPage(text, fonts)])[0].text == (
        "Figure 1: How it all works\nThe rate is computed as d -0.5 times the number of steps."
    )


def test_letter_pairs_with_their_own_code():
    """These letters used to vanish, so "different" became "di erent"."""
    page = clean([RawPage("a di\x82erent pa\x8aern, \x8ce ﬁrst")], keep_index=True)[0]
    assert page.text == "a different pattern, The first"
    assert page.raw_index[page.text.index("ff")] == page.raw_index[page.text.index("ff") + 1] == 4


def test_the_same_codes_in_other_files_are_not_letters():
    assert text_of("it costs \x80 100 or \x82so\x91") == "it costs 100 or so"


def test_letter_pairs_in_headings_and_split_words():
    raw = "Abstract\nThis is speci-\n\x80c.\n1 Introduction\nText.\n2 Classi\x80cation\nMore text."
    page = clean([RawPage(raw)])[0]
    assert "This is specific." in page.text
    assert page.sections[-1].title == "Classification"


def test_text_in_figures_that_is_shifted_by_29():
    line = document.SHIFTED_LINE.fullmatch("7KLQN>)LUVW\x03,\x03QHHG\x03WR")
    assert document._shift_back(line) == "Think[First I need to"


def test_a_shifted_line_with_an_unusual_character():
    line = document.SHIFTED_LINE.fullmatch("7KH\x03HQG\x03\U0010ffff")
    assert document._shift_back(line) == "The end \U0010ffff"


def test_a_footnote_stays_out_of_the_reference_list():
    rows = [
        ("We collected all of our data from the", "Times", 10.0),
        ("1 The licence allows use in research projects.", "Times", 8.0),
        ("public archive of a newspaper.", "Times", 10.0),
        ("References", "Times-Bold", 10.0),
        ("Smith, A. (2019). A long title about archives.", "Times", 10.0),
    ]
    text, fonts = "", {}
    for line, font, size in rows:
        fonts[len(text)] = (font, size, True)
        text += line + "\n"
    page = clean([RawPage(text, fonts)])[0]
    footnote = page.text.index("1 The licence")
    assert page.text.index("newspaper.") < footnote < page.text.index("References")
    assert page.section_at(footnote) == ""


def test_the_arxiv_stamp_does_not_cut_a_sentence():
    raw = "The model gives\narXiv:1809.04267v1 [cs.CL] 12 Sep 2018\neach answer a score."
    assert text_of(raw) == "The model gives each answer a score."
    glued = "with its rich mor\x02arXiv:1909.03135v1 [cs.CL] 6 Sep 2019\r\nphology and more"
    assert text_of(glued) == "with its rich morphology and more"


def test_a_footnote_does_not_cut_a_sentence_in_half():
    lines = [
        ("We collected all of our data from the", 10.0),
        ("1 The licence allows use in research projects.", 8.0),
        ("public archive of a newspaper. It has", 10.0),
        ("many articles.", 10.0),
    ]
    text, fonts = "", {}
    for line, size in lines:
        fonts[len(text)] = ("Times", size, True)
        text += line + "\n"
    page = clean([RawPage(text, fonts)], keep_index=True)[0]
    assert page.text == (
        "We collected all of our data from the public archive of a newspaper. It has many articles."
        "\n1 The licence allows use in research projects."
    )
    # Highlights still know where each letter is in the file.
    assert all(
        text[at] == char
        for char, at in zip(page.text, page.raw_index, strict=True)
        if char.isalnum()
    )


def test_letters_of_formulas_are_kept():
    """They used to vanish: "for every ≥ 2, which does not need to know ,"."""
    page = clean([RawPage("for every 𝑇 ≥ 2, where ℎ and 𝐓 differ")], keep_index=True)[0]
    assert page.text == "for every T ≥ 2, where h and T differ"
    high, low = "\ud835", "\udc47"  # PDFs can give the two halves of a letter
    text = document.SURROGATES.sub(document._join_surrogates, f"every {high}{low} ≥ 2")
    assert len(text) == len(f"every {high}{low} ≥ 2")
    assert text_of(text) == "every T ≥ 2"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("M\u00a8uller and Garc\u00b4\u0131a", "Müller and García"),
        ("Fran\u00b8cois Mu\u02dcnoz in \u02daA", "François Muñoz in Å"),
        ("a na\u00a8\u0131ve baseline", "a naïve baseline"),
        (
            "it\u00b4s the estimate \u02c6x of y\u02c6i",
            "it\u00b4s the estimate \u02c6x of y\u02c6i",
        ),
    ],
)
def test_accents_that_stand_apart(raw, expected):
    assert text_of(raw) == expected


def test_a_page_number_stuck_to_a_split_word():
    assert (
        text_of("we evaluate a free-running, self\x0212\r\n") == "we evaluate a free-running, self-"
    )


def test_the_abstract_starts_below_the_addresses():
    rows = [
        ("1 Universidad de Buenos Aires, Buenos Aires, Argentina", "Times-Italic"),
        ("In this work, we investigate vortices in a", "Times"),
        ("superconductor of a new kind.", "Times"),
    ]
    text, fonts = "", {}
    for line, font in rows:
        fonts[len(text)] = (font, 9.0, True)
        text += line + "\n"
    assert "Argentina\nIn this work" in clean([RawPage(text, fonts)])[0].text


def test_a_word_file_with_a_damaged_directory(monkeypatch):
    def broken(*args):
        raise ValueError("negative seek value -15872")

    monkeypatch.setattr(zipfile.ZipFile, "read", broken)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("word/document.xml", "<w/>")
    with pytest.raises(UnreadableFile, match="damaged"):
        load("a.docx", data.getvalue())


def test_a_compound_keeps_its_hyphen_at_a_line_break():
    """A third of the papers had words like "stateof-the-art", which no search could find."""
    text = text_of("a state-\r\nof-the-art model, trained end-\r\nto-end by transla-\r\ntion")
    assert text == "a state-of-the-art model, trained end-to-end by translation"
