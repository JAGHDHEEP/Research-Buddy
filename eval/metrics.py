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


def bootstrap(values: np.ndarray, rounds: int = 2000) -> tuple[float, float]:
    """95% confidence interval of a mean."""
    rng = np.random.default_rng(0)
    means = rng.choice(values, size=(rounds, len(values))).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
