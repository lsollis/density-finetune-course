"""Point estimates and bootstrap intervals for the reading stage. Arrays in, numbers out.

The woman is the unit throughout. Every interval comes from a bootstrap that resamples women,
each with all her exams: 10,000 draws by default, percentile limits, 95%, and a seed the caller
records. For the paired comparison, women are resampled within each direction (no implant first,
implant first).

The seeds of one fine-tuned variant are handled together: each measure is computed per seed, the
reported value is the mean over seeds with the lowest and highest beside it, and the interval is
for that mean, with the same women drawn for every seed. Seeds' probabilities are never averaged
here; the averaged model (`ensemble.py`) is passed to the reading as a model of its own.

Every measure and the counts it rests on are printed exactly, to four places. A measure on fewer
than `min_women` women is "not estimated", and a comparison is only split by direction when both
directions hold at least `min_women` women.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

DRAWS = 10_000
LEVEL = 95
N_CATEGORIES = 4

NOT_ENOUGH = "not estimated: fewer than {n} women"
#: The cut by direction is made only where every direction holds
#: the minimum number of women; otherwise the line is given without it.
NOT_CUT = ("not given: the cut by direction is not made, as a direction holds fewer than {n} "
           "women")


def direction_cut_made(sizes, min_women: int) -> bool:
    """Whether a line may be cut by direction: every direction holds `min_women` or more."""
    return all(n >= max(min_women, 1) for n in sizes)


def counts_by_direction(sizes: Mapping[str, int], min_women: int) -> dict:
    """The women of a line by direction, exact where the cut is made; else the
    line's total only, so that no direction's count is printed."""
    if direction_cut_made(sizes.values(), min_women):
        return {d: int(n) for d, n in sizes.items()}
    return {"all directions": int(sum(sizes.values())), "by direction": NOT_CUT.format(n=min_women)}


def score(probabilities) -> np.ndarray:
    """The mean category under the four probabilities: 1 times the first, plus 2 times the
    second, plus 3 times the third, plus 4 times the fourth. From 1 to 4."""
    return np.asarray(probabilities, dtype=float) @ np.arange(1.0, N_CATEGORIES + 1)


def predicted_category(probabilities) -> np.ndarray:
    """The category (1 to 4) with the largest probability; the lower one on an exact tie."""
    return np.argmax(np.asarray(probabilities, dtype=float), axis=-1) + 1


def _limits(draws: np.ndarray) -> tuple[float | None, float | None, int]:
    """The percentile limits of a set of draws, and how many draws were undefined."""
    undefined = int(np.isnan(draws).sum())
    if undefined == draws.size:
        return None, None, undefined
    low, high = np.nanpercentile(draws, [(100 - LEVEL) / 2, 100 - (100 - LEVEL) / 2])
    return float(low), float(high), undefined


def _round(value: float, digits: int, figures: int | None = None) -> float:
    """`value` to `digits` places or, where `figures` is given, to that many significant
    figures."""
    value = float(value)
    if figures is None or value == 0 or not np.isfinite(value):
        return round(value, digits)
    return float(f"{value:.{figures - 1}e}")


def _estimate(per_model: np.ndarray, draws: np.ndarray, digits: int = 4,
              figures: int | None = None) -> dict:
    """One reported value. `per_model` holds the measure for each seed (shape (m,)); `draws`
    holds it for each draw and seed (shape (draws, m)). Written to `digits` places or, where
    `figures` is given, to that many significant figures."""
    if np.isnan(per_model).any():
        return {"estimate": None, "why": "not defined on these exams"}
    low, high, undefined = _limits(draws.mean(axis=-1))
    result = {"estimate": _round(per_model.mean(), digits, figures),
              "interval, 95%": [None if low is None else _round(low, digits, figures),
                                None if high is None else _round(high, digits, figures)]}
    if per_model.size > 1:
        result["lowest and highest of the seeds"] = [_round(per_model.min(), digits, figures),
                                                     _round(per_model.max(), digits, figures)]
    if undefined:
        result["draws in which it was not defined"] = undefined
    return result


def _as_models(values) -> np.ndarray:
    """Values per woman as (women, models)."""
    values = np.asarray(values, dtype=float)
    return values[:, None] if values.ndim == 1 else values


def draw_indices(n: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """`draws` resamples of `n` women, as indices of shape (draws, n)."""
    return rng.integers(0, n, size=(draws, n))


def _line(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares line of y on x along the axis of women. `x` is (..., women) and `y` is
    (..., women, models). Returns its value at x = 0 and its slope, each (..., models). Not
    defined (nan) where every x is the same."""
    x_mean = x.mean(axis=-1, keepdims=True)
    y_mean = y.mean(axis=-2, keepdims=True)
    spread = ((x - x_mean) ** 2).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (((x - x_mean)[..., None] * (y - y_mean)).sum(axis=-2)
                 / np.where(spread > 0, spread, np.nan)[..., None])
    return y_mean[..., 0, :] - slope * x_mean, slope


SD_BY_DIRECTION = "standard deviation of the difference over women, by direction"


def paired_estimates(
    differences: Mapping[str, Sequence], directions: Sequence[str], *,
    against: Mapping[str, Mapping[str, Sequence]] | None = None,
    draws: int = DRAWS, seed: int = 0, min_women: int = 5,
    digits: int = 4, slope_figures: int | None = None,
) -> dict:
    """The estimates of a paired comparison from one difference per woman.

    `differences[direction]` holds the differences of the women of that direction (implant
    exam minus no-implant exam), as (women,) or, for several seeds, (women, seeds).
    `directions` names the two directions, the one in which the implant exam is the later exam
    first. `against[name][direction]` holds one number per woman (for example the signed years
    between her two exams, nan where it is not known) for a straight line of the difference
    against that number.

    Given, each with its interval:
      - the average of the two direction means, each direction counted equally;
      - the mean of each direction;
      - half the difference of the direction means (first direction minus second);
      - the plain mean over all women;
      - for each line: its value at zero and its slope, over the women who have the number.
    If a direction holds fewer than `min_women` women, the cut by direction is not made: no
    value by direction, no average, and no half difference;
    the plain mean stands alone. With fewer than `min_women` women in all, nothing is estimated.

    Every value is written to `digits` places; a slope to `slope_figures` significant figures
    where that is given.
    """
    def estimate(per_model, drawn_values, figures=None):
        return _estimate(per_model, drawn_values, digits, figures)

    rng = np.random.default_rng(seed)
    values = {d: _as_models(differences[d]) if len(differences[d]) else np.empty((0, 1))
              for d in directions}
    sizes = {d: len(values[d]) for d in directions}
    index = {d: draw_indices(sizes[d], draws, rng) if sizes[d] else None for d in directions}
    drawn = {d: values[d][index[d]] if sizes[d] else None for d in directions}  # (draws, n, m)
    total = sum(sizes.values())
    cut = direction_cut_made(sizes.values(), min_women)
    enough = dict.fromkeys(directions, cut)
    too_few = NOT_ENOUGH.format(n=min_women)
    not_cut = NOT_CUT.format(n=min_women)

    result: dict = {}
    means = {d: values[d].mean(axis=0) for d in directions if enough[d]}
    mean_draws = {d: drawn[d].mean(axis=1) for d in directions if enough[d]}
    first, second = directions
    if cut:
        result["average of the two direction means"] = estimate(
            (means[first] + means[second]) / 2, (mean_draws[first] + mean_draws[second]) / 2)
        result["mean by direction"] = {d: estimate(means[d], mean_draws[d]) for d in directions}
    else:
        result["average of the two direction means"] = not_cut
        result["mean by direction"] = not_cut
    # Computed for each seed, like every measure: one model
    # gives a number, several seeds their mean with the lowest and highest beside it.
    def spread(by_woman: np.ndarray):
        per_seed = by_woman.std(axis=0, ddof=1)
        if per_seed.size == 1:
            return round(float(per_seed[0]), digits)
        return {"estimate": round(float(per_seed.mean()), digits),
                "lowest and highest of the seeds": [round(float(per_seed.min()), digits),
                                                    round(float(per_seed.max()), digits)]}

    result[SD_BY_DIRECTION] = (
        {d: spread(values[d]) if sizes[d] > 1 else too_few for d in directions} if cut
        else not_cut)
    half = f"half the difference of the direction means ({first} minus {second})"
    if cut:
        result[half] = estimate((means[first] - means[second]) / 2,
                                (mean_draws[first] - mean_draws[second]) / 2)
    else:
        result[half] = not_cut
    if total >= max(min_women, 1):
        present = [d for d in directions if sizes[d]]
        pooled = np.concatenate([values[d] for d in present])
        pooled_draws = np.concatenate([drawn[d] for d in present], axis=1)
        result["plain mean over all women"] = estimate(
            pooled.mean(axis=0), pooled_draws.mean(axis=1))
        for name, numbers in (against or {}).items():
            x = np.concatenate([np.asarray(numbers[d], dtype=float) for d in present])
            x_draws = np.concatenate(
                [np.asarray(numbers[d], dtype=float)[index[d]] for d in present], axis=1)
            known = ~np.isnan(x)
            if known.sum() < max(min_women, 2) or np.ptp(x[known]) == 0:
                result[name] = "not given: too few women with the number, or no spread in it"
                continue
            # Women without the number are left out of the line, in the data and in each draw.
            at_zero, slope = _line(x[known], pooled[known])
            keep = ~np.isnan(x_draws)
            if keep.all():
                zero_draws, slope_draws = _line(x_draws, pooled_draws)
            else:
                zero_draws = np.full((draws, pooled.shape[1]), np.nan)
                slope_draws = np.full((draws, pooled.shape[1]), np.nan)
                for k in range(draws):
                    if keep[k].sum() >= 2:
                        zero_draws[k], slope_draws[k] = _line(
                            x_draws[k][keep[k]], pooled_draws[k][keep[k]])
            result[name] = {"women with the number": int(known.sum()),
                            "value at zero": estimate(at_zero, zero_draws),
                            "slope": estimate(slope, slope_draws, slope_figures)}
    else:
        result["plain mean over all women"] = too_few
    return result


def _weights() -> np.ndarray:
    grid = np.arange(N_CATEGORIES)
    return (grid[:, None] - grid[None, :]) ** 2 / (N_CATEGORIES - 1) ** 2


def agreement_from_tables(tables: np.ndarray) -> dict[str, np.ndarray]:
    """Measures of agreement from tables of counts shaped (..., 4, 4), reference by predicted.

    The quadratic-weighted kappa (nan where it is not defined: one category only in both), the
    share in exact agreement, the share within one category, and the mean of predicted minus
    reference category.
    """
    tables = np.asarray(tables, dtype=float)
    total = tables.sum(axis=(-2, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        share = tables / total[..., None, None]
        expected = share.sum(axis=-1)[..., :, None] * share.sum(axis=-2)[..., None, :]
        weights = _weights()
        chance = (weights * expected).sum(axis=(-2, -1))
        kappa = 1 - (weights * share).sum(axis=(-2, -1)) / np.where(chance > 0, chance, np.nan)
        grid = np.arange(N_CATEGORIES)
        gap = grid[None, :] - grid[:, None]          # predicted minus reference
        return {
            "quadratic-weighted kappa": kappa,
            "share in exact agreement": (share * (gap == 0)).sum(axis=(-2, -1)),
            "share within one category": (share * (np.abs(gap) <= 1)).sum(axis=(-2, -1)),
            "mean of predicted minus reference category": (share * gap).sum(axis=(-2, -1)),
        }


def tables_by_woman(woman: Sequence[int], reference: Sequence[int], predicted, n_women: int
                    ) -> np.ndarray:
    """Counts of reference by predicted category for each woman and model: (women, models, 4, 4).

    `woman` gives each exam's woman as a number from 0; `reference` its reference category
    (1 to 4); `predicted` its predicted category, (exams,) or (exams, models).
    """
    predicted = np.asarray(predicted)
    predicted = predicted[:, None] if predicted.ndim == 1 else predicted
    tables = np.zeros((n_women, predicted.shape[1], N_CATEGORIES, N_CATEGORIES))
    for model in range(predicted.shape[1]):
        np.add.at(tables, (np.asarray(woman), model, np.asarray(reference) - 1,
                           predicted[:, model] - 1), 1)
    return tables


def woman_counts(n_women: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """How often each woman appears in each draw: (draws, women), each row summing to women."""
    index = draw_indices(n_women, draws, rng)
    counts = np.zeros((draws, n_women))
    np.add.at(counts, (np.arange(draws)[:, None], index), 1)
    return counts


SHARES_OF_EXAMS = ("share in exact agreement", "share within one category")
#: A share is printed with its count and its total.
COUNTS_OF_EXAMS = {SHARES_OF_EXAMS[0]: "exams in exact agreement",
                   SHARES_OF_EXAMS[1]: "exams within one category"}
PLACES = "places to which the measures are printed"
EXACT_KAPPA_DIFFERENCE = "difference in kappa: estimate and interval limits before rounding"

# How shares are printed in tables that describe the women; the pairs record uses these.
SHARE_IN_WORDS = "not given: one of the two shares is given in words"
TOTAL_IN_WORDS_BELOW_10 = "not given: the count of exams is given in words and is below 10"


def share_in_words(counts, total: int, total_words: str, min_cell: int) -> str | None:
    """For tables that describe the women: a share whose count, or what is left of the total, is 1 up to
    `min_cell` - 1 is given in words. `counts` holds the count for each seed. None and all are
    given as numbers."""
    counts = [int(c) for c in np.atleast_1d(counts)]
    seeds = "" if len(counts) == 1 else " in one or more of the seeds"
    if any(0 < c < min_cell for c in counts):
        return f"fewer than {min_cell} of {total_words}{seeds}"
    if any(0 < total - c < min_cell for c in counts):
        return f"all but fewer than {min_cell} of {total_words}{seeds}"
    return None


def places_for(total: int, total_is_given: bool) -> int | None:
    """For tables that describe the women: two places; where the total is itself in words, two places
    only for a total of 100 or more, one for 10 to 99, and no measure below 10."""
    if total_is_given or total >= 100:
        return 2
    return 1 if total >= 10 else None


def _share_counts(tables: np.ndarray) -> dict[str, np.ndarray]:
    """For each seed, the exams in exact agreement and the exams within one category."""
    whole = np.asarray(tables).sum(axis=0)
    grid = np.arange(N_CATEGORIES)
    gap = np.abs(grid[None, :] - grid[:, None])
    return {SHARES_OF_EXAMS[0]: (whole * (gap == 0)).sum(axis=(-2, -1)),
            SHARES_OF_EXAMS[1]: (whole * (gap <= 1)).sum(axis=(-2, -1))}


def agreement_estimates(tables: np.ndarray, *, compared_with: np.ndarray | None = None,
                        draws: int = DRAWS, seed: int = 0, min_women: int = 5,
                        digits: int = 4, exact: dict | None = None) -> dict:
    """Agreement with the reference, with intervals by woman.

    `tables` is (women, models, 4, 4) from `tables_by_woman`, over the women with at least one
    exam. With `compared_with` (the same shape but for its models axis, for the same women), the
    result also gives each measure of `tables` minus that of `compared_with`, the same women
    drawn for both.

    Printed exactly: the women, the exams, and, beside each share, the
    exams it counts (one number per seed), every measure to `digits` places. With fewer than
    `min_women` women the measures are not estimated. A dictionary given as `exact` receives the
    difference in kappa before rounding, for a rule that reads its interval.
    """
    n_women = len(tables)
    n_exams = int(np.asarray(tables)[:, 0].sum()) if n_women else 0
    if n_women < max(min_women, 1):
        return {"women": n_women, "exams": n_exams, "measures": NOT_ENOUGH.format(n=min_women)}
    result = {"women": n_women, "exams": n_exams, PLACES: digits}
    rng = np.random.default_rng(seed)
    counts = woman_counts(n_women, draws, rng)

    def measures(by_woman: np.ndarray):
        whole = agreement_from_tables(by_woman.sum(axis=0))
        flat = by_woman.reshape(n_women, -1)
        drawn = agreement_from_tables((counts @ flat).reshape(draws, *by_woman.shape[1:]))
        return whole, drawn

    def with_counts(name: str, estimate: dict, by_woman: np.ndarray) -> dict:
        if name not in COUNTS_OF_EXAMS:
            return estimate
        counted = [int(c) for c in np.atleast_1d(_share_counts(by_woman)[name])]
        return {**estimate, COUNTS_OF_EXAMS[name]: counted[0] if len(counted) == 1 else counted}

    whole, drawn = measures(tables)
    result["measures"] = {
        name: with_counts(name, _estimate(whole[name], drawn[name], digits), tables)
        for name in whole}
    if compared_with is not None:
        other, other_drawn = measures(compared_with)
        result["minus the model it is compared with"] = {
            name: _estimate(
                np.atleast_1d(whole[name].mean() - other[name].mean()),
                (drawn[name].mean(axis=-1) - other_drawn[name].mean(axis=-1))[:, None], digits)
            for name in whole}
        if exact is not None:
            name = "quadratic-weighted kappa"
            low, high, _ = _limits(drawn[name].mean(axis=-1) - other_drawn[name].mean(axis=-1))
            exact[EXACT_KAPPA_DIFFERENCE] = (
                float(whole[name].mean() - other[name].mean()), low, high)
    return result


def kappa_between_parts(first: np.ndarray, second: np.ndarray, *, draws: int = DRAWS,
                        seed: int = 0, min_women: int = 5, digits: int = 4) -> dict | str:
    """The quadratic-weighted kappa on one part of the exams minus that on another, with its
    interval from the same draws of women.

    `first` and `second` are tables from `tables_by_woman` over one list of women, (women,
    models, 4, 4); a woman with no exam in a part has an empty table there. For several seeds
    the kappa of each part is the mean of the seeds.
    """
    n_women = len(first)
    if n_women < max(min_women, 1):
        return NOT_ENOUGH.format(n=min_women)
    counts = woman_counts(n_women, draws, np.random.default_rng(seed))
    name = "quadratic-weighted kappa"

    def kappa(by_woman: np.ndarray):
        flat = by_woman.reshape(n_women, -1)
        return (agreement_from_tables(by_woman.sum(axis=0))[name],
                agreement_from_tables((counts @ flat).reshape(draws, *by_woman.shape[1:]))[name])

    one, one_drawn = kappa(np.asarray(first))
    other, other_drawn = kappa(np.asarray(second))
    return _estimate(np.atleast_1d(one.mean() - other.mean()),
                     (one_drawn.mean(axis=-1) - other_drawn.mean(axis=-1))[:, None], digits)
