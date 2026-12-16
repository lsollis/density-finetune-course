"""Tests of the measures added for comparison with other studies, on
made-up numbers: each against an example worked by hand, and the kappas and AUCs against
scikit-learn where it is installed."""

import numpy as np
import pytest

from density_finetune import comparison as added
from density_finetune.estimates import (agreement_estimates, draw_indices, predicted_category,
                                        tables_by_woman)

# Ten exams, reference (rows) by predicted category. Row sums 3, 3, 2, 2; column sums 3, 4, 2, 1.
TABLE = np.array([[2, 1, 0, 0],
                  [0, 2, 1, 0],
                  [0, 1, 1, 0],
                  [1, 0, 0, 1]])


def made_up(n_women=40, per_woman=3, models=2, seed=0, places=2, mix=(0.15, 0.4, 0.3, 0.15)):
    """Exams of women with probabilities rounded hard, so that ties occur."""
    rng = np.random.default_rng(seed)
    woman = np.repeat(np.arange(n_women), per_woman)
    reference = rng.choice(4, size=len(woman), p=mix) + 1
    raw = rng.gamma(1.0, size=(len(woman), models, 4))
    raw[np.arange(len(woman)), :, reference - 1] += 0.7
    return woman, reference, np.round(raw / raw.sum(axis=-1, keepdims=True), places)


def test_the_kappas_of_a_table_worked_by_hand():
    # Unweighted: 6 of 10 agree; by chance (3x3 + 3x4 + 2x2 + 2x1) / 100 = 0.27.
    assert added.kappa(TABLE, added.disagreement(4, 0)) == pytest.approx(0.33 / 0.73)
    # Linear: observed (1 + 1 + 1 + 3) / 30 = 60 / 300; by chance (33 + 21 + 22 + 38) / 300.
    assert added.kappa(TABLE, added.disagreement(4, 1)) == pytest.approx(1 - 60 / 114)
    # Quadratic: observed (1 + 1 + 1 + 9) / 90 = 120 / 900; by chance (63 + 27 + 34 + 90) / 900.
    assert added.kappa(TABLE, added.disagreement(4, 2)) == pytest.approx(1 - 120 / 214)
    # Dense against not dense: 5 and 2 on the diagonal, 6 and 4 in the reference, 7 and 3
    # predicted. 0.7 agree; by chance 0.54. The three weightings are one.
    dense = added.dense_tables(TABLE)
    assert dense.tolist() == [[5, 1], [2, 2]]
    for power in (0, 1, 2):
        assert added.kappa(dense, added.disagreement(2, power)) == pytest.approx(0.16 / 0.46)
    # One category only, in both: nothing to divide by.
    assert np.isnan(added.kappa(np.diag([4, 0, 0, 0]), added.disagreement(4, 0)))


def test_top_2_and_top_3_with_ties_worked_by_hand():
    p = [[0.10, 0.20, 0.30, 0.40],   # order d c b a
         [0.10, 0.20, 0.30, 0.40],
         [0.25, 0.25, 0.10, 0.40],   # d, then a and b tied: the cut of two takes a
         [0.25, 0.25, 0.10, 0.40],
         [0.50, 0.50, 0.00, 0.00],   # a b, then c and d tied: the cut of three takes c
         [0.50, 0.50, 0.00, 0.00]]
    reference = [3, 2, 1, 2, 3, 4]
    hit, tie = added.in_top(p, reference, 2)
    assert hit.tolist() == [True, False, True, False, False, False]
    assert tie.tolist() == [False, False, True, True, False, False]
    hit, tie = added.in_top(p, reference, 3)
    assert hit.tolist() == [True, True, True, True, True, False]
    assert tie.tolist() == [False, False, False, False, True, True]
    # The first of the order is the predicted category, a tie included.
    top_1 = [added.in_top([row], [c], 1)[0][0] for row in p for c in predicted_category([row])]
    assert all(top_1)


def test_the_auc_worked_by_hand():
    # 0.9 beats all three others; 0.4 ties with one, beats one, loses to one: 4.5 of 6.
    won = added.pairs_won([0.9, 0.4, 0.4, 0.1, 0.5], [True, True, False, False, False],
                          [0, 0, 1, 1, 0], 2)
    assert won.tolist() == [[1.0, 3.5], [0.0, 0.0]]
    assert won.sum() / 6 == 0.75


def test_a_whole_line_worked_by_hand():
    """Twenty women with one exam each, five of each category. The model puts 0.7 on the
    reference, but for one exam of a, which it calls d (0.7) with 0.1 on the others."""
    reference = np.repeat([1, 2, 3, 4], 5)
    p = np.full((20, 1, 4), 0.1)
    p[np.arange(20), 0, reference - 1] = 0.7
    p[0, 0] = [0.1, 0.1, 0.1, 0.7]
    found = added.added_measures(range(20), reference, p, 20, draws=200, seed=1)
    m = found["measures"]
    assert (found["women"], found["exams"]) == (20, 20)
    assert m[added.ACCURACY]["estimate"] == 0.95 and m[added.ACCURACY]["exams"] == 19
    # The exam called d has a, b, and c tied behind it: the lower category, a, is taken.
    assert m[added.TOP[2]]["estimate"] == 1.0
    assert m[added.TOP[2]][added.TIES] == 20
    assert m[added.DENSE_ACCURACY]["estimate"] == 0.95
    # a: four of five beat all 15 others and one ties with all: (60 + 7.5) / 75 = 0.9.
    # d: the five of d tie with that one exam of a and beat 14: 5 x 14.5 / 75 = 0.9667.
    by_category = {c: m[added.CATEGORY_AUC][c]["estimate"] for c in "abcd"}
    assert by_category == {"a": 0.9, "b": 1.0, "c": 1.0, "d": 0.9667}
    assert m[added.MACRO_AUC]["estimate"] == round((0.9 + 1 + 1 + 14.5 / 15) / 4, 4)
    assert m[added.MACRO_AUC][added.AVERAGED] == list("abcd")
    assert "what it is" not in m[added.MACRO_AUC]
    # Unweighted kappa: by chance (4 x 5 + 5 x 5 + 5 x 5 + 6 x 5) / 400 = 0.25.
    assert m[added.UNWEIGHTED]["estimate"] == round(0.70 / 0.75, 4)


def test_the_kappas_and_the_aucs_agree_with_scikit_learn():
    metrics = pytest.importorskip("sklearn.metrics")
    for seed in range(5):
        woman, reference, p = made_up(seed=seed, models=1)
        found = added.added_measures(woman, reference, p, 40, draws=20)["measures"]
        predicted = predicted_category(p[:, 0])
        for name, weights in ((added.UNWEIGHTED, None), (added.LINEAR, "linear"),
                              (added.QUADRATIC, "quadratic")):
            assert found[name]["estimate"] == round(
                metrics.cohen_kappa_score(reference, predicted, weights=weights), 4)
        for weights in (None, "linear", "quadratic"):
            assert found[added.DENSE_KAPPA]["estimate"] == round(metrics.cohen_kappa_score(
                reference > 2, predicted > 2, weights=weights), 4)
        aucs = [metrics.roc_auc_score(reference == c + 1, p[:, 0, c]) for c in range(4)]
        assert [found[added.CATEGORY_AUC][c]["estimate"] for c in "abcd"] == [
            round(auc, 4) for auc in aucs]
        assert found[added.MACRO_AUC]["estimate"] == round(np.mean(aucs), 4)


def test_the_intervals_are_those_of_drawing_women_and_repeating_their_exams():
    """Every draw done again the plain way: the drawn women's exams written out, each measure
    computed on them as if they were the data."""
    woman, reference, p = made_up(n_women=30, models=2, seed=3)
    other = made_up(n_women=30, models=1, seed=4)[2][:, 0]
    draws = 60
    found = added.added_measures(woman, reference, p, 30, compared_with=other, draws=draws, seed=7)

    def plain(rows, probabilities):
        ref, q = reference[rows], probabilities[rows]
        table = np.zeros((4, 4))
        np.add.at(table, (ref - 1, predicted_category(q) - 1), 1)
        aucs = []
        for c in range(4):
            first, second = q[ref == c + 1, c], q[ref != c + 1, c]
            aucs.append(np.mean([(a > b) + 0.5 * (a == b) for a in first for b in second]))
        return {added.ACCURACY: np.trace(table) / len(rows),
                added.TOP[2]: added.in_top(q, ref, 2)[0].mean(),
                added.TOP[3]: added.in_top(q, ref, 3)[0].mean(),
                added.DENSE_ACCURACY: ((predicted_category(q) > 2) == (ref > 2)).mean(),
                added.MACRO_AUC: np.mean(aucs),
                added.UNWEIGHTED: added.kappa(table, added.disagreement(4, 0)),
                added.LINEAR: added.kappa(table, added.disagreement(4, 1)),
                added.QUADRATIC: added.kappa(table, added.disagreement(4, 2)),
                added.DENSE_KAPPA: added.kappa(added.dense_tables(table),
                                               added.disagreement(2, 0))}

    by_draw = []
    for drawn in draw_indices(30, draws, np.random.default_rng(7)):
        rows = np.concatenate([np.flatnonzero(woman == w) for w in drawn])
        by_draw.append([plain(rows, q) for q in (p[:, 0], p[:, 1], other)])
    whole = [plain(np.arange(len(woman)), q) for q in (p[:, 0], p[:, 1], other)]
    for name in whole[0]:
        values = np.array([[one[name] for one in draw] for draw in by_draw])
        mean, difference = values[:, :2].mean(axis=1), values[:, :2].mean(axis=1) - values[:, 2]
        one, two = found["measures"][name], found[added.MINUS][name]
        expected = (whole[0][name] + whole[1][name]) / 2
        assert one["estimate"] == pytest.approx(expected, abs=6e-5)
        assert one["interval, 95%"] == pytest.approx(
            list(np.percentile(mean, [2.5, 97.5])), abs=6e-5)
        assert one["lowest and highest of the seeds"] == pytest.approx(
            sorted([whole[0][name], whole[1][name]]), abs=6e-5)
        assert two["estimate"] == pytest.approx(expected - whole[2][name], abs=6e-5)
        assert two["interval, 95%"] == pytest.approx(
            list(np.percentile(difference, [2.5, 97.5])), abs=6e-5)


def test_the_quadratic_kappa_and_the_accuracy_are_those_of_rule_k4():
    woman, reference, p = made_up(seed=5)
    other = made_up(seed=6, models=1)[2][:, 0]
    found = added.added_measures(woman, reference, p, 40, compared_with=other, draws=300, seed=9)
    main = agreement_estimates(
        tables_by_woman(woman, reference, predicted_category(p), 40),
        compared_with=tables_by_woman(woman, reference, predicted_category(other), 40),
        draws=300, seed=9)
    for block in ("measures", added.MINUS):
        assert found[block][added.QUADRATIC] == main[block]["quadratic-weighted kappa"]
        for key in ("estimate", "interval, 95%"):
            assert found[block][added.ACCURACY][key] == main[block]["share in exact agreement"][key]


def test_a_model_minus_itself_is_zero():
    woman, reference, p = made_up(models=1)
    found = added.added_measures(woman, reference, p, 40, compared_with=p[:, 0], draws=100)
    for name, value in found[added.MINUS].items():
        for one in value.values() if name == added.CATEGORY_AUC else [value]:
            assert one["estimate"] == 0 and one["interval, 95%"] == [0, 0]


def test_a_category_of_fewer_than_5_exams_has_no_auc_and_is_named_as_left_out():
    reference = np.array([1] * 4 + [2] * 12 + [3] * 12 + [4] * 12)
    p = made_up(n_women=40, per_woman=1, models=1)[2]
    found = added.added_measures(range(40), reference, p, 40, compared_with=p[:, 0], draws=200)
    for block in ("measures", added.MINUS):
        m = found[block]
        assert m[added.CATEGORY_AUC]["a"] == added.TOO_FEW_EXAMS
        assert m[added.MACRO_AUC][added.AVERAGED] == ["b", "c", "d"]
        assert m[added.MACRO_AUC]["what it is"] == added.NOT_ALL_FOUR
    m = found["measures"]
    assert m[added.MACRO_AUC]["estimate"] == pytest.approx(
        np.mean([m[added.CATEGORY_AUC][c]["estimate"] for c in "bcd"]), abs=1e-4)
    assert found["exams by reference category"] == {"a": 4, "b": 12, "c": 12, "d": 12}


def test_draws_without_a_category_are_counted_and_too_many_take_the_interval_away():
    # All five exams of a belong to one woman of 20: about 36% of the draws leave her out.
    woman = np.array([0] * 5 + list(range(1, 20)))
    reference = np.array([1] * 5 + [2] * 10 + [3] * 9)
    p = made_up(n_women=24, per_woman=1, models=1, seed=2)[2]
    macro = added.added_measures(woman, reference, p, 20, draws=1000, seed=4)[
        "measures"][added.MACRO_AUC]
    left_out = sum(0 not in d for d in draw_indices(20, 1000, np.random.default_rng(4)))
    assert macro[added.UNDEFINED] == left_out and 300 < left_out < 420
    assert macro["interval, 95%"] == added.NO_INTERVAL
    assert isinstance(macro["estimate"], float)
    # Five women with one exam of a each, of 60: under 1 draw in 100 has none of them.
    reference = np.array([1] * 5 + [2] * 25 + [3] * 30)
    p = made_up(n_women=60, per_woman=1, models=1, seed=2)[2]
    macro = added.added_measures(range(60), reference, p, 60, draws=1000, seed=4)[
        "measures"][added.MACRO_AUC]
    assert 0 < macro[added.UNDEFINED] <= 10
    assert len(macro["interval, 95%"]) == 2


def test_fewer_than_5_women_means_no_measure():
    woman, reference, p = made_up(n_women=4, models=1)
    assert added.added_measures(woman, reference, p, 4)["measures"] == (
        "not estimated: fewer than 5 women")
