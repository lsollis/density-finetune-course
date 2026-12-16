"""Measures of agreement between a predicted category and a reference category.

Plain functions on whole-number categories (0 to 3 for the four density categories). They are
used by the training stage to choose a checkpoint on the validation women, and by the evaluation
stage.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def confusion_matrix(reference: Sequence[int], predicted: Sequence[int],
                     n_categories: int = 4) -> np.ndarray:
    """Counts of exams: rows are the reference category, columns the predicted category."""
    matrix = np.zeros((n_categories, n_categories), dtype=np.int64)
    for r, p in zip(reference, predicted, strict=True):
        matrix[int(r), int(p)] += 1
    return matrix


def quadratic_weighted_kappa(reference: Sequence[int], predicted: Sequence[int],
                             n_categories: int = 4) -> float | None:
    """Cohen's kappa with quadratic weights: 1 is full agreement, 0 is agreement by chance.

    A disagreement of d categories counts d squared. Returns None where the measure is not
    defined: with no exams, or when every reference and every prediction is one and the same
    category (chance disagreement is then zero and there is nothing to divide by).
    """
    observed = confusion_matrix(reference, predicted, n_categories).astype(np.float64)
    total = observed.sum()
    if total == 0:
        return None
    steps = np.arange(n_categories)
    weights = (steps[:, None] - steps[None, :]) ** 2 / (n_categories - 1) ** 2
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / total
    chance = (weights * expected).sum()
    if chance == 0:
        return None
    return float(1.0 - (weights * observed).sum() / chance)
