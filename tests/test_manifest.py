"""Tests of the manifest reader, on made-up manifests only."""

import csv

import pytest

from density_finetune.images import load_view
from density_finetune.manifest import (
    DUPLICATE_VIEW,
    MISSING_AND_DUPLICATE,
    MISSING_VIEW,
    REQUIRED_COLUMNS,
    ManifestError,
    read_manifest,
)
from density_finetune.model import load_pretrained_cnn, predict_exam
from density_finetune.synthetic import make_synthetic_dataset


@pytest.fixture
def dataset(tmp_path):
    """Six made-up women, two exams each, small images (the reader never opens them)."""
    return make_synthetic_dataset(tmp_path, n_women=6, exams_per_woman=2, height=64, width=48)


def rewrite(manifest_path, change):
    """Apply `change` to the list of rows and write the manifest back."""
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows = change(rows) or rows
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_made_up_manifest_reads_and_counts(dataset):
    manifest = read_manifest(dataset)
    counts = manifest.counts()

    assert counts["rows (images) read"] == 48
    assert counts["women in the manifest"] == 6
    assert counts["exams in the manifest"] == 12
    assert counts["exams that can be scored"] == 12
    assert counts["exams that cannot be scored, by reason"] == {}
    assert counts["women with a scorable exam, by set"] == {"train": 2, "validation": 2, "test": 2}
    assert counts["scorable exams, by implant"] == {"no implant": 6, "implant": 6}
    for exam in manifest.exams:
        assert all(path.is_file() for path in exam.image_paths.values())


def test_a_woman_in_two_sets_stops_the_run(dataset):
    def move_one_exam(rows):
        for row in rows:
            if row["exam_key"] == "SYN-W0001-E2":
                row["set"] = "test"  # her other exam is in train

    rewrite(dataset, move_one_exam)
    with pytest.raises(ManifestError, match="more than one value of `set`"):
        read_manifest(dataset)


def test_a_woman_partly_without_a_set_stops_the_run(dataset):
    def blank_one_exam(rows):
        for row in rows:
            if row["exam_key"] == "SYN-W0001-E2":
                row["set"] = ""

    rewrite(dataset, blank_one_exam)
    with pytest.raises(ManifestError, match="more than one value of `set`"):
        read_manifest(dataset)


def test_an_exam_with_two_women_stops_the_run(dataset):
    def give_one_image_to_another_woman(rows):
        rows[0]["woman_key"] = "SYN-W0004"  # also in train, so only this rule is broken

    rewrite(dataset, give_one_image_to_another_woman)
    with pytest.raises(ManifestError, match="more than one woman"):
        read_manifest(dataset)


def test_values_that_are_not_allowed_stop_the_run(dataset):
    def spoil(rows):
        rows[0]["view"] = "LCC"
        rows[1]["implant"] = "yes"
        rows[2]["density_reference"] = "3"
        rows[3]["set"] = "holdout"

    rewrite(dataset, spoil)
    with pytest.raises(ManifestError) as error:
        read_manifest(dataset)
    message = str(error.value)
    for column in ("`view`", "`implant`", "`density_reference`", "`set`"):
        assert column in message


def test_a_missing_column_stops_the_run(dataset):
    def drop_column(rows):
        return [{k: v for k, v in row.items() if k != "implant"} for row in rows]

    rewrite(dataset, drop_column)
    with pytest.raises(ManifestError, match="lacks these columns: implant"):
        read_manifest(dataset)


def test_exams_that_cannot_be_scored_are_counted_not_dropped_silently(dataset):
    def damage_three_exams(rows):
        # One exam loses a view; one gets a second image of a view; one has a view relabeled,
        # so that it has a view twice and lacks another.
        kept = [row for row in rows
                if not (row["exam_key"] == "SYN-W0001-E1" and row["view"] == "R-MLO")]
        extra = dict(next(row for row in kept
                          if row["exam_key"] == "SYN-W0002-E1" and row["view"] == "L-CC"))
        extra["image_path"] = "images/one-more.png"
        kept.append(extra)
        for row in kept:
            if row["exam_key"] == "SYN-W0003-E1" and row["view"] == "R-MLO":
                row["view"] = "L-MLO"
        return kept

    rewrite(dataset, damage_three_exams)
    manifest = read_manifest(dataset)

    assert manifest.n_exams == 12
    assert len(manifest.exams) == 9
    assert manifest.not_scorable == {MISSING_VIEW: 1, DUPLICATE_VIEW: 1, MISSING_AND_DUPLICATE: 1}
    assert len(manifest.exams) + sum(manifest.not_scorable.values()) == manifest.n_exams
    # The three damaged exams are each woman's first exam, which shows no implant.
    table = manifest.scorability_table()["exams, by implant status"]
    assert table["no implant"] == {
        "scorable": 3, MISSING_VIEW: 1, DUPLICATE_VIEW: 1, MISSING_AND_DUPLICATE: 1,
        "other reason": 0, "left out in the manifest": 0,
    }
    assert table["implant"]["scorable"] == 6


def test_exams_found_unscorable_later_are_counted_under_another_reason(dataset):
    manifest = read_manifest(dataset)
    later = {"SYN-W0001-E2": "an image is smaller than the model's input"}
    report = manifest.scorability_table(other_reasons=later)
    assert report["exams, by implant status"]["implant"]["other reason"] == 1
    assert report["exams, by implant status"]["implant"]["scorable"] == 5
    assert report["exams with another reason, by implant status and reason"]["implant"] == {
        "an image is smaller than the model's input": 1
    }


def test_error_messages_and_counts_hold_no_keys_or_paths(dataset):
    def break_several_rules(rows):
        rows[0]["view"] = "LCC"
        rows[5]["implant"] = ""

    manifest = read_manifest(dataset)
    text = repr(manifest.counts())
    rewrite(dataset, break_several_rules)
    with pytest.raises(ManifestError) as error:
        read_manifest(dataset)
    text += str(error.value)

    assert "SYN-" not in text
    assert ".png" not in text


def test_required_columns_are_the_documented_ones():
    assert REQUIRED_COLUMNS == (
        "woman_key", "exam_key", "view", "image_path", "density_reference", "set", "implant"
    )


def test_an_added_column_is_ignored(dataset):
    """A column the reader does not know, such as one for the kind of view, changes nothing."""
    before = read_manifest(dataset)

    def add_column(rows):
        for number, row in enumerate(rows):
            row["view_kind"] = "displaced" if number % 3 == 0 else ""

    rewrite(dataset, add_column)
    after = read_manifest(dataset)

    assert after.counts() == before.counts()
    assert after.scorability_table() == before.scorability_table()
    assert [exam.image_paths for exam in after.all_exams] == [
        exam.image_paths for exam in before.all_exams
    ]


def test_a_made_up_exam_goes_from_manifest_to_four_probabilities(tmp_path):
    """One full-size made-up exam, read through the manifest and scored by the pretrained CNN."""
    manifest_path = make_synthetic_dataset(tmp_path, n_women=1, exams_per_woman=1)
    exam = read_manifest(manifest_path).exams[0]

    views = {view: load_view(path) for view, path in exam.image_paths.items()}
    probabilities = predict_exam(load_pretrained_cnn("cpu"), views)

    assert probabilities.shape == (4,)
    assert probabilities.sum() == pytest.approx(1.0, abs=1e-5)
    assert (probabilities >= 0).all()


def test_small_counts_in_the_breakdowns_can_be_masked(dataset):
    counts = read_manifest(dataset).counts(min_cell=5)
    assert counts["women with a scorable exam, by set"] == {
        "train": "fewer than 5", "validation": "fewer than 5", "test": "fewer than 5"
    }
    assert counts["scorable exams, by implant"] == {"no implant": 6, "implant": 6}
    assert counts["exams in the manifest"] == 12


def test_exams_left_out_for_a_reason_about_the_image_are_counted_exactly(dataset):
    """One exam of twelve loses a view: a reason about the image, so
    with a minimum of 3 its count, and the count of exams that can be scored, are exact."""
    from density_finetune.manifest import is_given, mask_known

    rewrite(dataset, lambda rows: [
        row for row in rows
        if not (row["exam_key"] == rows[0]["exam_key"] and row["view"] == "R-MLO")])
    manifest = read_manifest(dataset)
    plain = manifest.counts()
    assert plain["exams that can be scored"] == 11
    assert plain["exams that cannot be scored, by reason"] == {MISSING_VIEW: 1}

    counts = manifest.counts(min_cell=3)
    assert counts["exams in the manifest"] == 12
    assert counts["exams that can be scored"] == 11
    assert counts["exams that cannot be scored, by reason"] == {MISSING_VIEW: 1}
    assert sorted(counts["scorable exams, by implant"].values()) == [5, 6]
    assert is_given(counts["exams that can be scored"])

    # The scorability table: exact, each row adding up to the exams of its implant status.
    table = manifest.scorability_table(min_cell=3)["exams, by implant status"]
    short = next(row for row in table.values() if row[MISSING_VIEW] != 0)
    assert short[MISSING_VIEW] == 1 and short["scorable"] == 5
    whole = next(row for row in table.values() if row[MISSING_VIEW] == 0)
    assert whole["scorable"] == 6

    # A count that is a part of several known counts.
    assert mask_known(176, (180, 178), 5) == "all but fewer than 5"
    assert mask_known(170, (180, 175), 5) == 170 and mask_known(180, (180,), 5) == 180
    assert mask_known(3, (), 5) == "fewer than 5"
    assert is_given(170) and not is_given("all but fewer than 5")


def test_a_quantile_is_given_only_with_enough_values_on_each_side():
    """With a minimum cell of 5 the median needs 10 values, the
    quartiles 20, and the 5th and 95th percentiles 100. No minimum and no maximum."""
    from density_finetune.manifest import QUANTILES, least_known, mask_part, quantiles

    assert "minimum" not in QUANTILES and "maximum" not in QUANTILES
    names = tuple(QUANTILES)

    def given(n, **more):
        result = quantiles(list(range(n)), names, 5, **more)
        return {name for name, value in result.items() if not isinstance(value, str)}

    assert given(9) == set()
    assert given(10) == {"median"} and given(19) == {"median"}
    assert given(20) == {"median", "lower quartile", "upper quartile"}
    assert given(99) == given(20) and given(100) == set(names)
    assert quantiles(list(range(9)), ("median",), 5, unit="women") == {
        "median": "not given: needs 10 women or more"}
    assert quantiles([], ("median",), 0) == {"median": "not given: needs 1 values or more"}
    assert quantiles([1, 2, 3], ("median",), 0) == {"median": 2.0}
    assert quantiles([0.012345, 0.012345], ("median",), 0, digits=2, scale=100.0) == {
        "median": 1.23}

    # Where the count beside the quantiles is in words, the rule is read on the smallest number
    # the words leave possible, so that a quantile given or not tells nothing more: 20 or 21
    # values of 22 are both "all but fewer than 5 of 22", and neither gives the quartiles.
    for n in (20, 21):
        shown = mask_part(n, 22, 5)
        assert shown == "all but fewer than 5"
        assert least_known(shown, n, 22, 5) == 18
        assert given(n, known=least_known(shown, n, 22, 5)) == {"median"}
    assert least_known(21, 21, 30, 5) == 21
    assert least_known("all", 21, 18, 5) == 18
    assert least_known("fewer than 5", 3, 30, 5) == 0

