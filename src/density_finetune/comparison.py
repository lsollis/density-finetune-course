"""Extra measures, so the results can be compared with other studies.

These were added on 2026-12-11, after the first results had been seen. The quadratic-weighted
kappa stays the main measure, and the verdict words (improved, lower, not determined) are only
given for it. Nothing here changes what `estimates.py` computes.

For one group of exams, and one model or the seeds of one variant:

- accuracy: the share of exams where the predicted category equals the reference;
- top-2 and top-3 accuracy: the share whose reference is among the two or three most probable
  categories (a tie at the cut-off goes to the lower category, and ties are counted);
- accuracy for dense (c, d) against not dense (a, b);
- the AUC of each category against the rest, and their mean (macro average). A category with
  fewer than 5 reference exams gets no AUC and is left out of the mean;
- kappa unweighted, linear-weighted, and quadratic-weighted, plus a kappa for dense against not
  dense (where all three weightings agree).

The intervals use the same bootstrap draws of women as the main kappa, so the same seed gives
the same draws.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .estimates import (DRAWS, N_CATEGORIES, NOT_ENOUGH, _estimate, agreement_from_tables,
                        predicted_category, tables_by_woman, woman_counts)

LETTERS = "abcd"
#: AUC: a category with fewer exams than this in the reference has no AUC. Not `--min-cell`.
MIN_EXAMS = 5
#: AUC: with more than 100 undefined draws of 10,000 the macro average has no interval. Kept as a
#: share so that it holds for another number of draws.
MAX_UNDEFINED = 0.01

ACCURACY = "accuracy (the share in exact agreement)"
TOP = {2: "top-2 accuracy", 3: "top-3 accuracy"}
DENSE_ACCURACY = "accuracy, dense (c, d) against not dense (a, b)"
MACRO_AUC = "macro-averaged AUC, each category against the rest"
CATEGORY_AUC = "AUC of each category against the rest"
UNWEIGHTED = "unweighted kappa, four categories"
LINEAR = "linear-weighted kappa, four categories"
QUADRATIC = "quadratic-weighted kappa, four categories"
DENSE_KAPPA = "kappa, dense (c, d) against not dense (a, b); the three weightings are equal"
MINUS = "minus the model it is compared with"

TIES = "exams with a tie in probability at the cut (broken toward the lower category)"
AVERAGED = "categories averaged"
UNDEFINED = "draws in which a category averaged has no exam in the reference, or no other exam"
TOO_FEW_EXAMS = f"not estimated: fewer than {MIN_EXAMS} exams of this category in the reference"
NO_OTHER_EXAM = "not estimated: every exam is of this category in the reference"
NO_CATEGORY = f"not estimated: no category has {MIN_EXAMS} exams or more and other exams beside it"
NO_INTERVAL = "not estimated: more than 1 in 100 draws hold no exam of a category averaged"
NOT_ALL_FOUR = ("the mean of the categories named, not of all four: not the macro average of a "
                "study that averages all four")


def kappa(tables, weights) -> np.ndarray:
    """1 - sum(w O) / sum(w E) for tables of counts (..., k, k), reference by predicted, with
    disagreement weights (k, k). Not defined (nan) where no disagreement is expected."""
    tables = np.asarray(tables, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = tables / tables.sum(axis=(-2, -1))[..., None, None]
        expected = share.sum(axis=-1)[..., :, None] * share.sum(axis=-2)[..., None, :]
        chance = (weights * expected).sum(axis=(-2, -1))
        return 1 - (weights * share).sum(axis=(-2, -1)) / np.where(chance > 0, chance, np.nan)


def disagreement(k: int, power: int) -> np.ndarray:
    """The kappa weights: power 0 unweighted, 1 linear, 2 quadratic."""
    gap = np.abs(np.arange(k)[:, None] - np.arange(k)[None, :])
    return (gap > 0).astype(float) if power == 0 else (gap / (k - 1)) ** power


def dense_tables(tables) -> np.ndarray:
    """Tables (..., 4, 4) joined to not dense (a, b) and dense (c, d): (..., 2, 2)."""
    tables = np.asarray(tables)
    return tables.reshape(*tables.shape[:-2], 2, 2, 2, 2).sum(axis=(-3, -1))


def in_top(probabilities, reference: Sequence[int], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Whether the reference (1 to 4) is among the k most probable categories, a tie going to
    the lower category, and whether there is a tie at the cut. `probabilities` is (exams, 4)."""
    p = np.asarray(probabilities, dtype=float)
    order = np.argsort(-p, axis=1, kind="stable")      # stable: the lower category first on a tie
    ranked = np.take_along_axis(p, order, axis=1)
    hit = (order[:, :k] == np.asarray(reference)[:, None] - 1).any(axis=1)
    return hit, ranked[:, k - 1] == ranked[:, k]


def pairs_won(values, positive, woman, n_women: int) -> np.ndarray:
    """For the AUC of `values`: over each positive exam and each other exam, 1 where the positive
    exam has the higher value and a half on a tie, summed by the women of the two exams."""
    values, positive, woman = (np.asarray(x) for x in (values, positive, woman))
    first, second = values[positive][:, None], values[~positive][None, :]
    won = (first > second) + 0.5 * (first == second)
    result = np.zeros((n_women, n_women))
    np.add.at(result, (woman[positive][:, None], woman[~positive][None, :]), won)
    return result


def _category_aucs(probabilities: np.ndarray, reference: np.ndarray, woman: np.ndarray,
                   counts: np.ndarray, categories: list[int]) -> dict[int, tuple]:
    """For each category, its AUC for each model (m,) and in each draw (draws, m). A draw with no
    exam of the category, or no other exam, gives nan."""
    n_women = counts.shape[1]
    found = {}
    for c in categories:
        positive = reference == c + 1
        n_positive = counts @ np.bincount(woman[positive], minlength=n_women)
        n_other = counts @ np.bincount(woman[~positive], minlength=n_women)
        pairs = n_positive * n_other
        whole, drawn = [], []
        for model in range(probabilities.shape[1]):
            won = pairs_won(probabilities[:, model, c], positive, woman, n_women)
            whole.append(won.sum() / (positive.sum() * (~positive).sum()))
            with np.errstate(divide="ignore", invalid="ignore"):
                drawn.append(((counts @ won) * counts).sum(axis=1)
                             / np.where(pairs > 0, pairs, np.nan))
        found[c] = (np.array(whole), np.stack(drawn, axis=1))
    return found


def _simple_measures(probabilities: np.ndarray, reference: np.ndarray, woman: np.ndarray,
                     counts: np.ndarray) -> tuple[dict, dict]:
    """Every measure but the AUCs, as name: (per model, per draw and model); and the counts of
    exams beside the shares, one number for each model."""
    n_women, n_models = counts.shape[1], probabilities.shape[1]
    by_woman = tables_by_woman(woman, reference, predicted_category(probabilities), n_women)
    whole = by_woman.sum(axis=0)
    drawn = (counts @ by_woman.reshape(n_women, -1)).reshape(len(counts), *by_woman.shape[1:])
    main, main_drawn = agreement_from_tables(whole), agreement_from_tables(drawn)

    def share_of(hits: np.ndarray) -> tuple:
        """`hits` is (exams, models)."""
        per_woman = np.zeros((n_women, n_models))
        np.add.at(per_woman, woman, hits)
        exams = counts @ np.bincount(woman, minlength=n_women)
        return hits.mean(axis=0), (counts @ per_woman) / exams[:, None]

    measures = {ACCURACY: (main["share in exact agreement"], main_drawn["share in exact agreement"])}
    beside = {ACCURACY: {"exams": np.trace(whole, axis1=-2, axis2=-1)}}
    for k, name in TOP.items():
        hits, ties = (np.stack(x, axis=1) for x in zip(
            *(in_top(probabilities[:, m], reference, k) for m in range(n_models))))
        measures[name] = share_of(hits.astype(float))
        beside[name] = {"exams": hits.sum(axis=0), TIES: ties.sum(axis=0)}
    dense, dense_drawn = dense_tables(whole), dense_tables(drawn)
    measures[DENSE_ACCURACY] = tuple(
        np.trace(t, axis1=-2, axis2=-1) / t.sum(axis=(-2, -1)) for t in (dense, dense_drawn))
    beside[DENSE_ACCURACY] = {"exams": np.trace(dense, axis1=-2, axis2=-1)}
    for name, power in ((UNWEIGHTED, 0), (LINEAR, 1)):
        weights = disagreement(N_CATEGORIES, power)
        measures[name] = (kappa(whole, weights), kappa(drawn, weights))
    # The main kappa function, so that the two printings of this kappa cannot differ.
    measures[QUADRATIC] = (main["quadratic-weighted kappa"], main_drawn["quadratic-weighted kappa"])
    weights = disagreement(2, 0)
    measures[DENSE_KAPPA] = (kappa(dense, weights), kappa(dense_drawn, weights))
    return measures, beside


def _plain(numbers) -> int | list[int]:
    numbers = [int(n) for n in np.atleast_1d(numbers)]
    return numbers[0] if len(numbers) == 1 else numbers


def added_measures(woman: Sequence[int], reference: Sequence[int], probabilities, n_women: int, *,
                   compared_with=None, draws: int = DRAWS, seed: int = 0, min_women: int = 5,
                   digits: int = 4) -> dict:
    """The measures added for comparison with other studies, on one line, with their intervals.

    `woman` gives each exam's woman as a number from 0, `reference` its category (1 to 4), and
    `probabilities` is (exams, models, 4): for several seeds each measure is the mean over the
    seeds with the lowest and highest beside it. With `compared_with`, (exams, 4), each
    measure minus that of the other model is given too, the same women drawn for both.
    """
    if n_women < max(min_women, 1):
        return {"women": n_women, "exams": len(reference),
                "measures": NOT_ENOUGH.format(n=min_women)}
    woman, reference = np.asarray(woman), np.asarray(reference)
    probabilities = np.asarray(probabilities, dtype=float)
    counts = woman_counts(n_women, draws, np.random.default_rng(seed))

    in_category = np.bincount(reference - 1, minlength=N_CATEGORIES)
    used = [c for c in range(N_CATEGORIES) if MIN_EXAMS <= in_category[c] < len(reference)]

    def measured(p: np.ndarray) -> tuple:
        simple, beside = _simple_measures(p, reference, woman, counts)
        return simple, beside, _category_aucs(p, reference, woman, counts, used)

    def with_aucs(simple: dict, aucs: dict, beside: dict) -> dict:
        """The measures as printed, the AUCs after the shares and before the kappas."""
        result = {name: {**_estimate(*values, digits),
                         **{what: _plain(n) for what, n in beside.get(name, {}).items()}}
                  for name, values in simple.items()}
        kappas = {name: result.pop(name) for name in (UNWEIGHTED, LINEAR, QUADRATIC, DENSE_KAPPA)}
        if used:
            drawn = np.mean([aucs[c][1] for c in used], axis=0)     # nan if any of them is
            undefined = int(np.isnan(drawn).any(axis=1).sum())
            macro = _estimate(np.mean([aucs[c][0] for c in used], axis=0), drawn, digits)
            macro.pop("draws in which it was not defined", None)
            if undefined > MAX_UNDEFINED * draws:
                macro["interval, 95%"] = NO_INTERVAL
            macro[AVERAGED] = [LETTERS[c] for c in used]
            if len(used) < N_CATEGORIES:
                macro["what it is"] = NOT_ALL_FOUR
            macro[UNDEFINED] = undefined
            result[MACRO_AUC] = macro
        else:
            result[MACRO_AUC] = NO_CATEGORY
        result[CATEGORY_AUC] = {
            LETTERS[c]: _estimate(*aucs[c], digits) if c in used
            else NO_OTHER_EXAM if in_category[c] >= MIN_EXAMS else TOO_FEW_EXAMS
            for c in range(N_CATEGORIES)}
        return {**result, **kappas}

    simple, beside, aucs = measured(probabilities)
    result = {"women": n_women, "exams": len(reference),
              "exams by reference category": {LETTERS[c]: int(in_category[c])
                                              for c in range(N_CATEGORIES)},
              "measures": with_aucs(simple, aucs, beside)}
    if compared_with is not None:
        other, _, other_aucs = measured(np.asarray(compared_with, dtype=float)[:, None, :])

        def minus(one: tuple, two: tuple) -> tuple:
            return (np.atleast_1d(one[0].mean() - two[0].mean()),
                    (one[1].mean(axis=-1) - two[1].mean(axis=-1))[:, None])

        result[MINUS] = with_aucs({name: minus(simple[name], other[name]) for name in simple},
                                  {c: minus(aucs[c], other_aucs[c]) for c in used}, {})
    return result
