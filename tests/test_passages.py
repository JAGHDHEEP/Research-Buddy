from research_buddy.document import Page, Paper, Section
from research_buddy.passages import split_paper, split_sentences


def test_abbreviations_do_not_end_a_sentence():
    text = "We follow Smith et al. They used, e.g. BERT (see Fig. 2). It scored 93.4 points."
    # "et al. They" is ambiguous. Joining two sentences is better than cutting one in half.
    assert [s.text for s in split_sentences(text)] == [
        "We follow Smith et al. They used, e.g. BERT (see Fig. 2).",
        "It scored 93.4 points.",
    ]


def test_offsets_point_at_the_sentence():
    text = 'He said "stop at once." Then he made two points:\n• First point of two\n• Second point'
    sentences = split_sentences(text)
    assert [s.text for s in sentences] == [
        'He said "stop at once."',
        "Then he made two points:",
        "First point of two",
        "Second point",
    ]
    assert all(text[s.start : s.end] == s.text for s in sentences)


def test_passages_stay_inside_a_section_and_skip_references():
    text = "Intro text. " * 60 + "Method text. " * 5 + "Smith 2019. " * 5
    method, references = text.index("Method"), text.index("Smith")
    starts = {"Introduction": 0, "Method": method, "References": references}
    page = Page(1, text, [Section(title, at, at) for title, at in starts.items()])
    passages = split_paper(Paper("p", [page]))
    assert {p.section for p in passages} == {"Introduction", "Method"}
    assert all(p.end - p.start <= 400 for p in passages)
    assert not any("Smith" in p.text for p in passages)
    assert not any("Intro" in p.text and "Method" in p.text for p in passages)


def test_no_text_is_lost():
    text = "One short sentence here. " * 80
    passages = split_paper(Paper("p", [Page(1, text.strip())]))
    assert " ".join(p.text for p in passages) == text.strip()


def test_a_very_short_sentence_keeps_its_neighbour():
    """ "We used Adam." alone would be too short to show, and used to be hidden."""
    texts = [s.text for s in split_sentences("We used Adam. The learning rate was 0.001.")]
    assert texts == ["We used Adam. The learning rate was 0.001."]


def test_section_numbers_and_small_letters_do_not_end_a_sentence():
    text = "2.1. Data comes from three public sources. We use fastText vs. iPhone logs here."
    assert len(split_sentences(text)) == 2


def test_text_without_full_stops_is_cut():
    """Tables and author lists can run on for pages."""
    text = "Ada Lovelace, Alan Turing, " * 100
    sentences = split_sentences(text)
    assert max(len(s.text) for s in sentences) <= 600
    assert " ".join(s.text for s in sentences) == text.strip()


def test_other_scripts():
    german = "Überall wird das Modell trainiert. Ähnliche Werte fanden wir auch hier."
    chinese = "我们使用两个数据集进行训练。结果比以前的方法更好。"
    assert len(split_sentences(german)) == len(split_sentences(chinese)) == 2


def test_a_sentence_that_continues_on_the_next_page():
    pages = [
        Page(1, "We like whales and boats a lot. This is the first half of a"),
        Page(2, "sentence about whales and boats. This one is separate."),
        Page(3, "A new page with a new sentence."),
    ]
    first, second, third = split_paper(Paper("p", pages))
    whole = "This is the first half of a sentence about whales and boats."
    assert first.full_text.endswith(whole)
    assert second.full_text.startswith(whole)
    assert first.text.endswith("the first half of a")  # only this part is on the page
    assert not second.after
    assert not third.before


def test_a_word_that_continues_on_the_next_page():
    pages = [Page(1, "The scan is self-"), Page(2, "gated and quick.")]
    assert split_paper(Paper("p", pages))[0].full_text == "The scan is self-gated and quick."


def test_a_paper_with_nothing_to_search():
    assert split_paper(Paper("p", [Page(1, "")])) == []
