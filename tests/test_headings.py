import pytest

from research_buddy.headings import Line, find_headings, is_searchable

BODY = ("Times", 10.0)
BOLD = ("Times-Bold", 12.0)
FILLER = [("The body of the paper goes on and on, line after line, as they do.", *BODY)] * 8


def titles(*pages, bookmarks=()):
    lines = [[Line(i, *line) for i, line in enumerate(page)] for page in pages]
    found = find_headings(lines, list(bookmarks))
    return [heading.title for _, heading in sorted(found.items())]


def test_a_font_tells_headings_from_table_rows():
    page = [("1 Introduction", *BOLD), ("2 Layers", "Times", 8.0), ("2 Method", *BOLD), *FILLER]
    assert titles(page) == ["Introduction", "Method"]


def test_one_missed_heading_does_not_lose_the_rest():
    page = [("1 Introduction", *BOLD), ("3 Results", *BOLD), ("7 Layers", *BOLD), *FILLER]
    assert titles(page) == ["Introduction", "Results"]


def test_roman_numerals_and_lettered_subsections():
    page = [
        ("I. INTRODUCTION", *BODY),
        ("II. SYSTEM MODEL", *BODY),
        ("A. Channel State", "Times-Italic", 10.0),
        ("B. Noise", "Times-Italic", 10.0),
        ("III. RESULTS", *BODY),
        *FILLER,
    ]
    assert titles(page) == ["INTRODUCTION", "SYSTEM MODEL", "Channel State", "Noise", "RESULTS"]


def test_a_long_heading_continues_on_the_next_line():
    page = [
        ("1 A Rather Long Heading About Graph", *BOLD),
        ("Neural Networks", *BOLD),
        ("The text starts here and is not part of it.", *BODY),
        *FILLER,
    ]
    assert titles(page) == ["A Rather Long Heading About Graph Neural Networks"]


def test_a_list_in_italics_is_not_a_set_of_headings():
    page = [("1. The first of our many claims", "Times-Italic", 10.0), *FILLER]
    assert titles(page) == []


def test_labels_in_a_figure_are_not_headings():
    assert titles([("1 T1 T[SEP] ... TN", *BOLD), *FILLER]) == []


def test_bookmarks_win():
    page = [("Overview of", *BODY), ("everything", *BODY), ("What we did", *BODY)]
    page += [("Closing words", *BODY), ("1 Layers", *BOLD), *FILLER]
    marks = [(0, "1 Overview of everything"), (0, "2 What we did"), (0, "3 Closing words")]
    assert titles(page, bookmarks=marks) == [
        "Overview of everything",
        "What we did",
        "Closing words",
    ]


def test_the_appendix_is_not_part_of_the_references():
    """Up to half of some papers was missing from the search because of this."""
    references = [("References", *BOLD)]
    references += [("Smith, A. 2019. A paper. In Proceedings, 2019, pages 1 to 10.", *BODY)] * 9
    with_heading = [("A Training Details", *BOLD), *FILLER]
    assert titles(references, with_heading) == ["References", "Appendix A: Training Details"]
    assert titles(references, FILLER) == ["References", "Appendix"]
    assert titles(references, references[1:]) == ["References"]


def test_a_reference_list_without_a_heading():
    page = [*FILLER, *((f"[{i}] A. Smith, Nature {i}, 45 (201{i}).", *BODY) for i in range(1, 7))]
    assert titles(page) == ["References"]


def test_a_contents_page_is_not_searched():
    rows = ["1 Introduction 1", "2 Method 3", "2.1 Data 4", "3 Results 7", "4 Discussion 9"]
    rows += ["References 12", "A Details 15"]
    assert titles([(row, *BODY) for row in rows], FILLER) == ["Contents", ""]
    assert not is_searchable("Contents")


@pytest.mark.parametrize(
    "name", ["References", "BIBLIOGRAPHY", "Works Cited", "Bibliographical References"]
)
def test_names_of_the_reference_list(name):
    assert not is_searchable(name)


def test_real_paper(bert):
    found = [s.title for page in bert.pages for s in page.sections if s.body > s.start]
    assert found[:6] == [
        "Abstract",
        "Introduction",
        "Related Work",
        "Unsupervised Feature-based Approaches",
        "Unsupervised Fine-tuning Approaches",
        "Transfer Learning from Supervised Data",
    ]
    assert "References" in found
    assert "Appendix C: Additional Ablation Studies" in found
