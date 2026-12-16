"""Tests of the estimates and intervals of the reading stage, on made-up numbers."""

import numpy as np
import pytest

from density_finetune.estimates import (
    agreement_estimates,
    agreement_from_tables,
    paired_estimates,
    predicted_category,
    score,
    tables_by_woman,
)
from density_finetune.measures import quadratic_weighted_kappa

FIRST, SECOND = "no implant first", "implant first"
DIRECTIONS = (FIRST, SECOND)
HALF = f"half the difference of the direction means ({FIRST} minus {SECOND})"


def test_the_score_is_the_mean_category_and_the_predicted_category_the_most_probable():
    assert score([1, 0, 0, 0]) == 1 and score([0, 0, 0, 1]) == 4
    assert score([0.1, 0.2, 0.3, 0.4]) == pytest.approx(3.0)
    np.testing.assert_allclose(score([[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]]), [1.5, 3.5])
    assert predicted_category([0.1, 0.2, 0.3, 0.4]) == 4
    assert predicted_category([0.4, 0.4, 0.1, 0.1]) == 1          # a tie: the lower category
    np.testing.assert_array_equal(predicted_category([[0, 1, 0, 0], [0, 0, 1, 0]]), [2, 3])


def test_the_primary_estimate_counts_each_direction_equally():
    """Six women with no implant first, all at 1.0; two with the implant first, all at 3.0."""
    result = paired_estimates({FIRST: [1.0] * 6, SECOND: [3.0] * 2}, DIRECTIONS,
                              draws=500, seed=1, min_women=0)
    # Half of 1.0 plus half of 3.0, whatever the sizes of the two groups.
    assert result["average of the two direction means"] == {
        "estimate": 2.0, "interval, 95%": [2.0, 2.0]}
    assert result["mean by direction"][FIRST]["estimate"] == 1.0
    assert result["mean by direction"][SECOND]["estimate"] == 3.0
    assert result[HALF]["estimate"] == -1.0
    # The plain mean leans to the larger group: (6 x 1 + 2 x 3) / 8. Its interval has no width
    # because women are drawn within each direction, so every draw holds six and two.
    assert result["plain mean over all women"] == {"estimate": 1.5, "interval, 95%": [1.5, 1.5]}


def test_the_interval_of_a_direction_mean_is_what_drawing_women_gives():
    rng = np.random.default_rng(0)
    values = rng.normal(0.3, 0.5, size=400)
    result = paired_estimates({FIRST: values, SECOND: values[:50] + 1.0}, DIRECTIONS,
                              draws=4000, seed=7)
    mean = result["mean by direction"][FIRST]
    assert mean["estimate"] == pytest.approx(values.mean(), abs=1e-4)
    half_width = 1.96 * values.std() / np.sqrt(len(values))
    low, high = mean["interval, 95%"]
    assert low == pytest.approx(values.mean() - half_width, abs=0.006)
    assert high == pytest.approx(values.mean() + half_width, abs=0.006)
    balanced = result["average of the two direction means"]
    assert balanced["estimate"] == pytest.approx(
        (values.mean() + values[:50].mean() + 1.0) / 2, abs=1e-4)
    assert balanced["interval, 95%"][0] < balanced["estimate"] < balanced["interval, 95%"][1]
    # The same seed gives the same interval; another seed gives another.
    again = paired_estimates({FIRST: values, SECOND: values[:50] + 1.0}, DIRECTIONS,
                             draws=4000, seed=7)
    other = paired_estimates({FIRST: values, SECOND: values[:50] + 1.0}, DIRECTIONS,
                             draws=4000, seed=8)
    assert again == result and other != result


def test_a_line_against_years_returns_its_value_at_zero_and_its_slope():
    years = {FIRST: np.array([1.0, 2.0, 3.0, 4.0]), SECOND: np.array([-1.0, -2.0, -3.0, np.nan])}
    exact = {d: 0.25 + 0.1 * np.nan_to_num(years[d]) for d in DIRECTIONS}
    result = paired_estimates(exact, DIRECTIONS, against={"line against years": years},
                              draws=300, seed=3, min_women=0)
    line = result["line against years"]
    assert line["women with the number"] == 7          # the woman without years is left out
    assert line["value at zero"]["estimate"] == pytest.approx(0.25)
    assert line["slope"]["estimate"] == pytest.approx(0.1)
    low, high = line["slope"]["interval, 95%"]
    assert low == pytest.approx(0.1) and high == pytest.approx(0.1)


def test_a_direction_of_fewer_than_5_women_means_no_cut_by_direction():
    # A direction of 3 women. The line is given without the cut:
    # its plain mean only, nothing by direction, no average, no half difference.
    from density_finetune.estimates import NOT_CUT, SD_BY_DIRECTION

    not_cut = NOT_CUT.format(n=5)
    result = paired_estimates({FIRST: [0.1] * 6, SECOND: [0.2] * 3}, DIRECTIONS, draws=100)
    assert result["mean by direction"] == not_cut
    assert result["average of the two direction means"] == not_cut
    assert result[HALF] == not_cut and result[SD_BY_DIRECTION] == not_cut
    assert result["plain mean over all women"]["estimate"] == pytest.approx(0.1333, abs=1e-4)
    # Fewer than 5 women in all: not estimated.
    none = paired_estimates({FIRST: [0.1] * 2, SECOND: []}, DIRECTIONS, draws=100)
    assert none["plain mean over all women"] == "not estimated: fewer than 5 women"


def test_the_counts_of_a_line_by_direction_follow_the_cut():
    from density_finetune.estimates import NOT_CUT, counts_by_direction

    assert counts_by_direction({FIRST: 6, SECOND: 5}, 5) == {FIRST: 6, SECOND: 5}
    assert counts_by_direction({FIRST: 6, SECOND: 3}, 5) == {
        "all directions": 9, "by direction": NOT_CUT.format(n=5)}
    assert counts_by_direction({FIRST: 6, SECOND: 0}, 5)["all directions"] == 6


def test_seeds_are_averaged_measure_by_measure_and_their_range_is_shown():
    """Three seeds of one variant: the same women, three columns of differences."""
    three = np.column_stack([np.full(8, 0.1), np.full(8, 0.2), np.full(8, 0.6)])
    result = paired_estimates({FIRST: three, SECOND: three + 1.0}, DIRECTIONS, draws=200, seed=0)
    mean = result["mean by direction"][FIRST]
    assert mean["estimate"] == pytest.approx(0.3)
    assert mean["lowest and highest of the seeds"] == [0.1, 0.6]
    assert result["average of the two direction means"]["estimate"] == pytest.approx(0.8)


def test_agreement_measures_match_the_plain_kappa_and_the_simple_shares():
    reference = np.array([1, 1, 2, 2, 3, 3, 4, 4, 2, 3])
    predicted = np.array([1, 2, 2, 2, 3, 4, 4, 3, 1, 3])
    tables = tables_by_woman(np.arange(10), reference, predicted, 10)
    measures = agreement_from_tables(tables.sum(axis=0))
    assert measures["quadratic-weighted kappa"][0] == pytest.approx(
        quadratic_weighted_kappa(reference - 1, predicted - 1))
    assert measures["share in exact agreement"][0] == pytest.approx(0.6)
    assert measures["share within one category"][0] == pytest.approx(1.0)
    assert measures["mean of predicted minus reference category"][0] == pytest.approx(0.0)
    # One category only on both sides: kappa is not defined, and is reported so.
    flat = tables_by_woman(np.arange(6), np.full(6, 2), np.full(6, 2), 6)
    assert np.isnan(agreement_from_tables(flat.sum(axis=0))["quadratic-weighted kappa"][0])
    result = agreement_estimates(flat, draws=50)
    assert result["measures"]["quadratic-weighted kappa"]["estimate"] is None
    assert result["measures"]["share in exact agreement"]["estimate"] == 1.0


def test_the_interval_of_agreement_draws_women_not_exams():
    """Two women with fifty exams each: every exam of the first agrees with the reference, and
    no exam of the second does. Draws of two women hold the first twice, one of each, or the
    second twice, so the share in exact agreement is 1, 0.5, or 0, and its 95% interval runs
    from 0 to 1. If exams were drawn, the interval would be about 0.4 to 0.6."""
    woman = np.repeat([0, 1], 50)
    reference = np.tile([1, 2, 3, 4, 2], 20)
    predicted = np.where(woman == 0, reference, np.where(reference < 4, reference + 1, 3))
    tables = tables_by_woman(woman, reference, predicted, 2)
    result = agreement_estimates(tables, draws=2000, seed=5, min_women=0)
    assert result["women"] == 2 and result["exams"] == 100
    exact = result["measures"]["share in exact agreement"]
    assert exact["estimate"] == 0.5 and exact["interval, 95%"] == [0.0, 1.0]
    assert agreement_estimates(tables, draws=10) == {
        "women": 2, "exams": 100, "measures": "not estimated: fewer than 5 women"}


def test_a_variant_is_compared_with_the_pretrained_model_on_the_same_draws():
    rng = np.random.default_rng(2)
    woman = np.repeat(np.arange(40), 3)
    reference = rng.integers(1, 5, size=120)
    pretrained = np.clip(reference + rng.integers(-1, 2, size=120), 1, 4)
    # Three seeds of a variant; the first equals the pretrained model, the others are perfect.
    variant = np.column_stack([pretrained, reference, reference])
    base = tables_by_woman(woman, reference, pretrained, 40)
    tuned = tables_by_woman(woman, reference, variant, 40)
    result = agreement_estimates(tuned, compared_with=base, draws=1000, seed=4)
    kappa = result["measures"]["quadratic-weighted kappa"]
    base_kappa = quadratic_weighted_kappa(reference - 1, pretrained - 1)
    # Measures of agreement are printed to four places.
    assert kappa["estimate"] == round((base_kappa + 2) / 3, 4)
    assert kappa["lowest and highest of the seeds"] == [round(base_kappa, 4), 1.0]
    difference = result["minus the model it is compared with"]["quadratic-weighted kappa"]
    assert difference["estimate"] == round(2 * (1 - base_kappa) / 3, 4)
    assert difference["interval, 95%"][0] > 0
    # A model compared with itself differs by nothing in every draw.
    same = agreement_estimates(base, compared_with=base, draws=200, seed=4)
    assert same["minus the model it is compared with"]["share in exact agreement"] == {
        "estimate": 0.0, "interval, 95%": [0.0, 0.0]}


def made_up_exams(n_women, per_woman, one_off, further=0):
    """Tables for `n_women` women with `per_woman` exams each. The first `one_off` exams are
    predicted one category above the reference and the next `further` two above."""
    total = n_women * per_woman
    reference = np.tile([1, 2], total // 2 + 1)[:total]
    predicted = reference.copy()
    predicted[:one_off] += 1
    predicted[one_off:one_off + further] += 2
    return tables_by_woman(np.repeat(np.arange(n_women), per_woman), reference, predicted,
                           n_women)


EXACT, WITHIN = "share in exact agreement", "share within one category"


def test_a_share_is_printed_exactly_with_its_count():
    # No share in words, four places, and the exams it counts beside it.
    from density_finetune.estimates import PLACES

    def measures(*args, **options):
        return agreement_estimates(made_up_exams(*args), draws=200, seed=1, **options)

    # 200 exams: 166 agree, 190 within one category.
    result = measures(50, 4, 24, 10)
    assert result["exams"] == 200 and result["women"] == 50 and result[PLACES] == 4
    assert result["measures"][EXACT]["estimate"] == 0.83
    assert result["measures"][EXACT]["exams in exact agreement"] == 166
    assert result["measures"][WITHIN]["exams within one category"] == 190
    for measure in result["measures"].values():
        for value in (measure["estimate"], *measure["interval, 95%"]):
            assert value == round(value, 4)
    # 3 exams further than one category apart, and 2 in exact agreement: exact, never words.
    within = measures(50, 4, 31, 3)["measures"][WITHIN]
    assert within["estimate"] == 0.985 and within["exams within one category"] == 197
    exact = measures(50, 4, 198)["measures"][EXACT]
    assert exact["estimate"] == 0.01 and exact["exams in exact agreement"] == 2
    # Fewer than 5 women: not estimated, the counts exact.
    assert measures(3, 2, 0) == {"women": 3, "exams": 6,
                                 "measures": "not estimated: fewer than 5 women"}


def test_a_difference_of_shares_is_given_and_the_kappa_before_rounding_is_kept():
    from density_finetune.estimates import EXACT_KAPPA_DIFFERENCE

    base = made_up_exams(50, 4, 31, 3)
    one_seed = made_up_exams(50, 4, 10, 10)
    exact: dict = {}
    result = agreement_estimates(one_seed, compared_with=base, draws=200, seed=1, exact=exact)
    differences = result["minus the model it is compared with"]
    assert differences[WITHIN]["estimate"] == round(190 / 200 - 197 / 200, 4)
    assert differences[EXACT]["estimate"] == round(180 / 200 - 166 / 200, 4)
    kappa = differences["quadratic-weighted kappa"]
    estimate, low, high = exact[EXACT_KAPPA_DIFFERENCE]
    assert round(estimate, 4) == kappa["estimate"]
    assert [round(low, 4), round(high, 4)] == kappa["interval, 95%"]

    # Two seeds of a variant: each seed's count beside the share, and the seeds' range.
    two_seeds = np.concatenate([made_up_exams(50, 4, 10, 10), made_up_exams(50, 4, 10, 2)], axis=1)
    within = agreement_estimates(two_seeds, draws=200, seed=1)["measures"][WITHIN]
    assert within["exams within one category"] == [190, 198]
    assert within["lowest and highest of the seeds"] == [0.95, 0.99]


def test_a_slope_is_written_to_two_significant_figures_and_a_limit_keeps_its_sign():
    """A limit below zero that rounds to zero is
    printed with its sign, so that a word read from the limit and the printed interval agree."""
    import json

    from density_finetune.estimates import _round

    assert _round(0.012345, 2, figures=2) == 0.012
    assert _round(-7.1428, 2, figures=2) == -7.1
    assert _round(123.4, 2, figures=2) == 120.0
    assert _round(0.0, 2, figures=2) == 0.0
    assert _round(0.4433, 2) == 0.44
    assert json.dumps(_round(-0.004, 2)) == "-0.0" and json.dumps(_round(0.004, 2)) == "0.0"

    rng = np.random.default_rng(3)
    differences = {FIRST: rng.normal(0.3, 0.2, size=30), SECOND: rng.normal(0.1, 0.2, size=30)}
    years = {FIRST: rng.uniform(1, 3, size=30), SECOND: -rng.uniform(1, 3, size=30)}
    result = paired_estimates(differences, DIRECTIONS, against={"years": years}, draws=200,
                              seed=1, digits=2, slope_figures=2)
    for name in ("average of the two direction means", HALF, "plain mean over all women"):
        for value in (result[name]["estimate"], *result[name]["interval, 95%"]):
            assert value == round(value, 2)
    slope = result["years"]["slope"]["estimate"]
    assert slope == float(f"{slope:.1e}")
    assert result["years"]["value at zero"]["estimate"] == round(
        result["years"]["value at zero"]["estimate"], 2)
    # Without the arguments the function keeps four places (the callers choose).
    plain = paired_estimates(differences, DIRECTIONS, draws=200, seed=1)
    assert plain["plain mean over all women"]["estimate"] != round(
        plain["plain mean over all women"]["estimate"], 2)


def test_the_standard_deviation_by_direction_and_the_kappa_of_two_parts():
    """Asked after the first reading."""
    from density_finetune.estimates import SD_BY_DIRECTION, kappa_between_parts

    differences = {FIRST: [0.1, 0.3, 0.5, 0.7, 0.9], SECOND: [0.2, 0.2, 0.2, 0.2, 0.2, 0.2]}
    result = paired_estimates(differences, DIRECTIONS, draws=100, seed=1, digits=2)
    assert result[SD_BY_DIRECTION] == {
        FIRST: round(float(np.std(differences[FIRST], ddof=1)), 2), SECOND: 0.0}
    few = paired_estimates({FIRST: [0.1, 0.3], SECOND: differences[SECOND]}, DIRECTIONS,
                           draws=100, seed=1)
    assert few[SD_BY_DIRECTION].startswith("not given: the cut by direction is not made")
    # Several seeds: the standard deviation of each seed, then their mean
    # with the lowest and highest; not the standard deviation of each woman's mean over seeds.
    seeds = np.column_stack([differences[FIRST], [0.5, 0.5, 0.5, 0.5, 0.5],
                             [0.9, 0.7, 0.5, 0.3, 0.1]])
    one = float(np.std(differences[FIRST], ddof=1))
    several = paired_estimates({FIRST: seeds, SECOND: np.zeros((6, 3))}, DIRECTIONS, draws=100,
                               seed=1, digits=2)[SD_BY_DIRECTION]
    assert several[FIRST] == {"estimate": round(2 * one / 3, 2),
                              "lowest and highest of the seeds": [0.0, round(one, 2)]}
    assert seeds.mean(axis=1).std(ddof=1) == pytest.approx(0.0)      # what it is not

    # The same exams in both parts: no difference in any draw.
    rng = np.random.default_rng(6)
    woman = np.repeat(np.arange(30), 2)
    reference = rng.integers(1, 5, size=60)
    predicted = np.clip(reference + rng.integers(-1, 2, size=60), 1, 4)
    tables = tables_by_woman(woman, reference, predicted, 30)
    assert kappa_between_parts(tables, tables, draws=200, seed=2) == {
        "estimate": 0.0, "interval, 95%": [0.0, 0.0]}
    # A part in full agreement against the first: one minus its kappa, to four places.
    perfect = tables_by_woman(woman, reference, reference, 30)
    kappa = quadratic_weighted_kappa(reference - 1, predicted - 1)
    found = kappa_between_parts(perfect, tables, draws=200, seed=2)
    assert found["estimate"] == round(1 - kappa, 4)
    assert found["interval, 95%"][0] > 0
    assert kappa_between_parts(tables[:3], tables[:3], draws=10) == (
        "not estimated: fewer than 5 women")
