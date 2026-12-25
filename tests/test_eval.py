"""Checks on the measuring itself: a wrong ruler gives confident wrong numbers."""

from eval.metrics import summarise


def width(result):
    low, high = result["ci"]
    return high - low


def test_questions_about_one_paper_do_not_count_as_independent():
    found = [1.0] * 50 + [0.0] * 50
    ten_papers = [str(i // 10) for i in range(100)]
    all_different = [str(i) for i in range(100)]
    assert summarise(found, ten_papers)["mean"] == summarise(found, all_different)["mean"] == 0.5
    assert width(summarise(found, ten_papers)) > 2 * width(summarise(found, all_different))
