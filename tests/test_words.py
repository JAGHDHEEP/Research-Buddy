import pytest

from research_buddy.words import count_words, keywords, stem


@pytest.mark.parametrize(
    "forms",
    [
        "tune tuned tunes tuning",
        "box boxes",
        "study studies studied",
        "stop stopped stopping",
        "class classes",
        "bias biases",
        "analysis analyses",
        "dataset datasets",
        "propose proposed proposes",
    ],
)
def test_forms_of_a_word_match(forms):
    assert len({stem(word) for word in forms.split()}) == 1


def test_different_words_stay_different():
    words = "speed need string spring corpus gpt2 bed loss los 1990s".split()
    assert len({stem(word) for word in words}) == len(words)


def test_accents_ligatures_and_scripts():
    assert keywords("The naïve ﬁne‑grained état") == keywords("naive fine-grained etat")
    assert keywords("训练数据") == list("训练数据")
    assert count_words("训练数据训练数据") == 5
