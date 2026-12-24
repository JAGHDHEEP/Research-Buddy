from research_buddy.document import Page, Paper
from research_buddy.passages import split_paper, split_sentences


def test_abbreviations_do_not_end_a_sentence():
    text = "We follow Smith et al. They used, e.g. BERT (see Fig. 2). It scored 93.4 points."
    # "et al. They" is ambiguous. Joining two sentences is better than cutting one in half.
    assert [s.text for s in split_sentences(text)] == [
        "We follow Smith et al. They used, e.g. BERT (see Fig. 2).",
        "It scored 93.4 points.",
    ]


def test_offsets_point_at_the_sentence():
    text = 'He said "stop." Then:\n• First point\n• Second point'
    sentences = split_sentences(text)
    assert [s.text for s in sentences] == [
        'He said "stop."',
        "Then:",
        "First point",
        "Second point",
    ]
    assert all(text[s.start : s.end] == s.text for s in sentences)


def test_passages_stay_inside_a_section_and_skip_references():
    text = "Intro text. " * 60 + "Method text. " * 5 + "Smith 2019. " * 5
    method, references = text.index("Method"), text.index("Smith")
    page = Page(1, text, [(0, "Introduction"), (method, "Method"), (references, "References")])
    passages = split_paper(Paper("p", [page]))
    assert {p.section for p in passages} == {"Introduction", "Method"}
    assert all(p.end - p.start <= 400 for p in passages)
    assert not any("Smith" in p.text for p in passages)
    assert not any("Intro" in p.text and "Method" in p.text for p in passages)


def test_no_text_is_lost():
    text = "One short sentence here. " * 80
    passages = split_paper(Paper("p", [Page(1, text.strip())]))
    assert " ".join(p.text for p in passages) == text.strip()
