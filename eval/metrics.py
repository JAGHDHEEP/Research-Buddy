"""How much of the hand-marked evidence did a search find?"""

from __future__ import annotations

import numpy as np

from .qasper import Span


def coverage(found: list[Span], gold: list[list[Span]]) -> float:
    """Share of the evidence characters inside `found`, for the best-matching annotator."""
    best = 0.0
    for spans in gold:
        hit = total = 0
        for page, start, end in spans:
            covered = np.zeros(end - start, dtype=bool)
            for other, a, b in found:
                if other == page:
                    covered[max(0, a - start) : max(0, b - start)] = True
            hit += int(covered.sum())
            total += end - start
        best = max(best, hit / total)
    return best


def take(order: np.ndarray, spans: list[Span], budget: int) -> list[Span]:
    """Follow a ranking until the character budget is spent."""
    chosen: list[Span] = []
    used = 0
    for i in order:
        size = spans[i][2] - spans[i][1]
        if chosen and used + size > budget:
            break
        chosen.append(spans[i])
        used += size
    return chosen


def summarise(values: list[float], papers: list[str], rounds: int = 5000) -> dict:
    """The mean, with a 95% confidence interval from a bootstrap.

    Questions about the same paper succeed or fail together, so whole papers are drawn, not
    single questions. Drawing questions would make the interval look narrower than it is.
    """
    _, group = np.unique(papers, return_inverse=True)
    totals = np.bincount(group, weights=values)
    counts = np.bincount(group)
    drawn = np.random.default_rng(0).integers(len(counts), size=(rounds, len(counts)))
    means = totals[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean": round(float(np.mean(values)), 3),
        "ci": [round(float(low), 3), round(float(high), 3)],
    }


def show(name: str, result: dict) -> None:
    low, high = result["ci"]
    print(f"  {result['mean']:.1%}  [{low:.1%}, {high:.1%}]  {name}")
