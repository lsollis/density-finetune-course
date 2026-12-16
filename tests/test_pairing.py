"""Tests of exam order, the pairing rules, and the counts that come before scoring.

Made-up manifests only. The reader never opens an image, so no image files are needed here.
"""

import csv
import json
import random

import pytest

from density_finetune.counts import counts_before_scoring, main as counts_main
from density_finetune.manifest import NO_IMAGE, ManifestError, read_manifest
from density_finetune.pairing import (
    ADJACENT,
    IMPLANT_FIRST,
    NO_IMPLANT_FIRST,
    NO_SCORABLE_BOTH,
    NO_SCORABLE_FIRST,
    NO_SCORABLE_SECOND,
    NOT_ADJACENT,
    PairingError,
    SplitError,
    check_split,
    derive_pairings,
    pairing_counts,
    repeated_view_limit,
    split_report,
)
from density_finetune.synthetic import make_synthetic_dataset

VIEWS = ("L-CC", "R-CC", "L-MLO", "R-MLO")
OK, MISSING, REPEATED, BOTH, NO_IMG = "ok", "missing", "repeated", "both", "no image"


def write_manifest(folder, women, orders=None, with_order=True, shuffle=False, sets=None):
    """Write a made-up manifest. `women` maps a woman key to her exams in exam order, each
    (implant, kind) with kind one of OK, MISSING, REPEATED, BOTH, NO_IMG. `orders` can give the
    exam_order values of a woman instead of 1, 2, 3, and `sets` her set instead of "test"."""
    rows = []
    for woman, exams in women.items():
        for index, (implant, kind) in enumerate(exams):
            views = list(VIEWS) if kind != NO_IMG else [""]
            if kind in (MISSING, BOTH):
                views.remove("R-MLO")
            if kind in (REPEATED, BOTH):
                views.append("L-CC")
            order = (orders or {}).get(woman, range(1, len(exams) + 1))[index]
            for n, view in enumerate(views):
                row = {
                    "woman_key": woman, "exam_key": f"{woman}-E{index + 1}", "view": view,
                    "image_path": f"{woman}-E{index + 1}-{n}.png" if view else "",
                    "density_reference": "b",
                    "set": (sets or {}).get(woman, "test"), "implant": str(implant),
                }
                if with_order:
                    row["exam_order"] = str(order)
                rows.append(row)
    if shuffle:
        random.Random(0).shuffle(rows)
    path = folder / "manifest.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def rewrite(manifest_path, change):
    """Apply `change` to the list of rows and write the manifest back."""
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows = change(rows) or rows
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def pairings_of(folder, women, **options):
    manifest = read_manifest(write_manifest(folder, women, **options))
    return {p.woman_key: p for p in derive_pairings(manifest)}


def pair_keys(pairing):
    return pairing.no_implant_exam.exam_key, pairing.implant_exam.exam_key


def test_primary_pair_is_the_last_of_the_first_run_and_the_first_of_the_second(tmp_path):
    pairings = pairings_of(tmp_path, {
        "A": [(0, OK), (0, OK), (1, OK), (1, OK)],
        "B": [(1, OK), (1, OK), (0, OK)],
        "C": [(0, OK), (1, OK), (0, OK), (1, OK)],
        "D": [(0, OK), (0, OK)],
        "E": [(1, OK)],
    })

    assert set(pairings) == {"A", "B", "C"}  # D and E are not paired women
    assert pairings["A"].direction == NO_IMPLANT_FIRST
    assert pair_keys(pairings["A"]) == ("A-E2", "A-E3")
    assert pairings["B"].direction == IMPLANT_FIRST
    assert pair_keys(pairings["B"]) == ("B-E3", "B-E2")
    assert pairings["C"].n_runs == 4
    assert pair_keys(pairings["C"]) == ("C-E1", "C-E2")  # the third and fourth runs never enter
    for pairing in pairings.values():
        assert pairing.adjacent is True
        assert pairing.implant_exam.implant and not pairing.no_implant_exam.implant


def test_an_exam_that_cannot_be_scored_is_skipped_and_the_pair_is_not_adjacent(tmp_path):
    pairings = pairings_of(tmp_path, {
        "A": [(0, OK), (0, MISSING), (1, OK)],
        "B": [(1, OK), (0, REPEATED), (0, OK)],
    })
    assert pair_keys(pairings["A"]) == ("A-E1", "A-E3")
    assert pairings["A"].adjacent is False
    assert pair_keys(pairings["B"]) == ("B-E3", "B-E1")
    assert pairings["B"].adjacent is False


def test_a_woman_without_a_scorable_exam_in_her_first_two_runs_has_no_pair(tmp_path):
    pairings = pairings_of(tmp_path, {
        "A": [(0, MISSING), (1, OK)],
        "B": [(0, OK), (1, MISSING), (0, OK), (1, OK)],  # scorable exams in later runs only
        "C": [(1, BOTH), (0, REPEATED)],
    })
    assert not any(p.has_pair for p in pairings.values())
    assert pairings["A"].no_pair_reason == NO_SCORABLE_FIRST
    assert pairings["B"].no_pair_reason == NO_SCORABLE_SECOND
    assert pairings["C"].no_pair_reason == NO_SCORABLE_BOTH
    assert len(pairings["B"].scorable_no_implant_exams) == 2  # still there for the all-exams analysis


def test_order_comes_from_exam_order_not_from_the_order_of_rows(tmp_path):
    pairings = pairings_of(
        tmp_path, {"A": [(1, OK), (0, OK), (0, OK)]},
        orders={"A": [9, 2, 5]},  # by exam_order: E2 (no implant), E3 (no implant), E1 (implant)
        shuffle=True,
    )
    assert pairings["A"].direction == NO_IMPLANT_FIRST
    assert pair_keys(pairings["A"]) == ("A-E3", "A-E1")
    assert pairings["A"].adjacent is False  # 5 and 9: exams lie between that are not listed


def test_adjacent_means_consecutive_exam_order_numbers(tmp_path):
    women = {"A": [(0, OK), (1, OK)], "B": [(0, OK), (1, OK)], "C": [(0, OK), (0, NO_IMG), (1, OK)]}
    pairings = pairings_of(tmp_path, women, orders={"A": [4, 5], "B": [4, 6]})
    assert pairings["A"].adjacent is True
    assert pairings["B"].adjacent is False   # an exam that could not be listed lies between
    assert pairings["C"].adjacent is False   # an exam with no image lies between
    assert pair_keys(pairings["C"]) == ("C-E1", "C-E3")


def test_only_seen_exams_decide_who_is_paired_and_where_the_runs_are(tmp_path):
    pairings = pairings_of(tmp_path, {
        "A": [(0, OK), (1, NO_IMG)],                    # her only implant exam was never seen
        "B": [(0, OK), (1, NO_IMG), (0, OK), (1, OK)],  # the unseen exam breaks no run
        "C": [(1, NO_IMG), (0, OK), (1, OK)],           # the unseen exam sets no direction
    })
    assert "A" not in pairings
    assert pairings["B"].n_runs == 2
    assert pair_keys(pairings["B"]) == ("B-E3", "B-E4")
    assert pairings["B"].adjacent is True
    assert pairings["C"].direction == NO_IMPLANT_FIRST
    assert pair_keys(pairings["C"]) == ("C-E2", "C-E3")


def test_an_exam_with_no_image_is_listed_counted_apart_and_never_scored(tmp_path):
    manifest = read_manifest(write_manifest(tmp_path, {
        "A": [(0, OK), (1, NO_IMG), (1, OK)], "B": [(1, NO_IMG)]}))
    assert manifest.n_exams == 4 and len(manifest.exams) == 2
    assert manifest.not_scorable == {NO_IMAGE: 2}
    assert [exam.seen for exam in manifest.all_exams] == [True, False, True, False]

    report = manifest.scorability_table()
    assert report["exams, by implant status"]["implant"] == {
        "scorable": 1, "a view missing only": 0, "a view repeated only": 0,
        "a view missing and a view repeated": 0, "other reason": 0,
        "left out in the manifest": 0}
    assert report[
        "exams with no image on file (not split: their implant status is not confirmed)"] == 2


def test_a_blank_view_must_come_with_a_blank_path_and_stand_alone(tmp_path):
    def spoiled(change):
        path = write_manifest(tmp_path, {"A": [(0, OK), (1, NO_IMG)]})
        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        change(rows)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return path

    with pytest.raises(ManifestError, match="must both be filled, or both be blank"):
        read_manifest(spoiled(lambda rows: rows[0].update(view="")))
    with pytest.raises(ManifestError, match="must both be filled, or both be blank"):
        read_manifest(spoiled(lambda rows: rows[-1].update(image_path="somewhere.png")))
    with pytest.raises(ManifestError, match="blank `view` .no image. and other rows"):
        read_manifest(spoiled(lambda rows: rows[-1].update(exam_key=rows[0]["exam_key"],
                                                            implant="0", exam_order="1")))


def test_a_woman_with_exams_of_both_statuses_may_not_be_in_training_or_validation(tmp_path):
    women = {
        "A": [(0, OK), (1, OK)],            # paired
        "B": [(0, MISSING), (1, OK)],       # paired: a seen exam decides even if not scorable
        "C": [(1, OK), (1, OK)],            # not paired
        "D": [(0, NO_IMG), (1, OK)],        # not paired: the other exam was never seen
        "E": [(0, OK)],
    }

    def manifest_with(sets):
        return read_manifest(write_manifest(tmp_path, women, sets=sets))

    fine = manifest_with({"C": "train", "D": "validation", "E": "development"})
    check_split(fine)
    assert split_report(fine, min_cell=0) == {
        "women with exams of both implant statuses, by set": {"test": 2},
        "of them, in training or validation": 0,
        "none of them is in training or validation": True,
    }

    for misplaced_set in ("train", "validation"):
        with pytest.raises(SplitError, match="1 woman .women. with exams of both") as error:
            check_split(manifest_with({"B": misplaced_set, "C": "train"}))
        assert "B-E" not in str(error.value)

    report = counts_before_scoring(manifest_with({"A": "train"}), min_cell=0)
    assert report["split"]["none of them is in training or validation"] is False


def test_the_scorable_exams_can_be_narrowed_by_the_caller(tmp_path):
    manifest = read_manifest(write_manifest(tmp_path, {"A": [(0, OK), (0, OK), (1, OK)]}))
    still_scorable = {"A-E1", "A-E3"}  # as if A-E2 failed when its images were prepared
    pairing = derive_pairings(manifest, still_scorable)[0]
    assert pair_keys(pairing) == ("A-E1", "A-E3")
    assert pairing.adjacent is False


def test_counts_before_scoring(tmp_path):
    women = {
        "A": [(0, OK), (0, OK), (1, OK)],
        "B": [(0, OK), (0, MISSING), (1, OK), (1, OK), (1, OK)],
        "C": [(0, OK), (1, OK), (0, OK)],
        "D": [(1, OK), (0, OK)],
        "E": [(1, MISSING), (0, OK)],
        "F": [(0, OK)],
    }
    manifest = read_manifest(write_manifest(tmp_path, women))
    counts = pairing_counts(derive_pairings(manifest), min_cell=0)

    assert counts["paired women"] == 5
    assert counts["paired women, by direction"] == {NO_IMPLANT_FIRST: 3, IMPLANT_FIRST: 2}
    assert sum(counts["paired women with more than two runs, by direction"].values()) == 1
    assert counts["paired women with a primary pair, by direction"] == {
        NO_IMPLANT_FIRST: {ADJACENT: 2, NOT_ADJACENT: 1},
        IMPLANT_FIRST: {ADJACENT: 1, NOT_ADJACENT: 0},
    }
    assert counts["paired women without a primary pair, by direction and reason"] == {
        NO_IMPLANT_FIRST: {NO_SCORABLE_FIRST: 0, NO_SCORABLE_SECOND: 0, NO_SCORABLE_BOTH: 0},
        IMPLANT_FIRST: {NO_SCORABLE_FIRST: 1, NO_SCORABLE_SECOND: 0, NO_SCORABLE_BOTH: 0},
    }
    # Median and quartiles, for all women and by direction; no fewest and no most
    #.
    per_woman = counts["scorable implant exams per paired woman"]
    assert set(per_woman) == {"all paired women", "by direction"}
    assert set(per_woman["all paired women"]) == {"lower quartile", "median", "upper quartile"}
    assert per_woman["all paired women"]["median"] == 1
    assert set(per_woman["by direction"]) == {NO_IMPLANT_FIRST, IMPLANT_FIRST}
    assert counts["scorable no-implant exams per paired woman"]["all paired women"]["median"] == 1
    assert "minimum" not in json.dumps(counts["scorable implant exams per paired woman"])
    assert "maximum" not in json.dumps(counts["scorable implant exams per paired woman"])

    masked = pairing_counts(derive_pairings(manifest))  # minimum cell size 5 by default
    # Five women: no quantile (the median needs 10 values, the quartiles 20).
    assert masked["scorable implant exams per paired woman"]["all paired women"] == {
        "lower quartile": "not given: needs 20 women or more",
        "median": "not given: needs 10 women or more",
        "upper quartile": "not given: needs 20 women or more"}
    assert masked["paired women"] == 5
    assert masked["paired women, by direction"] == {
        NO_IMPLANT_FIRST: "fewer than 5", IMPLANT_FIRST: "fewer than 5"}
    assert masked["paired women with a primary pair, by direction"][IMPLANT_FIRST][NOT_ADJACENT] == 0

    everything = json.dumps(counts_before_scoring(manifest))
    for key in women:
        assert f'"{key}-E' not in everything and ".png" not in everything


def test_exam_order_must_be_a_whole_number_the_same_within_an_exam_and_different_between(tmp_path):
    def spoiled(change):
        path = write_manifest(tmp_path, {"A": [(0, OK), (1, OK)]})
        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        change(rows)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return path

    for bad in ("0", "1.5", "", "first", "-1"):
        with pytest.raises(ManifestError, match="`exam_order` is not a whole number from 1"):
            read_manifest(spoiled(lambda rows: rows[0].update(exam_order=bad)))

    with pytest.raises(ManifestError, match="more than one value of `exam_order`"):
        read_manifest(spoiled(lambda rows: rows[0].update(exam_order="7")))

    def same_order_for_both_exams(rows):
        for row in rows:
            row["exam_order"] = "1"

    with pytest.raises(ManifestError, match="two exams with the same value of `exam_order`"):
        read_manifest(spoiled(same_order_for_both_exams))


def test_a_manifest_without_exam_order_is_valid_but_gives_no_pairs(tmp_path):
    manifest = read_manifest(write_manifest(tmp_path, {"A": [(0, OK), (1, OK)]}, with_order=False))
    assert manifest.has_exam_order is False
    assert len(manifest.exams) == 2
    with pytest.raises(PairingError, match="exam_order"):
        derive_pairings(manifest)
    report = counts_before_scoring(manifest)
    assert report["pairing"].startswith("not derived")
    assert report["repeated views"]["within the limit"] is None


DECIDING = "exams of paired women, by implant status (these decide)"
INFORMATION = "all exams in the manifest, by implant status (for information)"


def test_repeated_views_within_and_over_the_share_limit(tmp_path):
    def manifest_with(n_ok, n_repeated, others=None):
        women = {f"W{i}": [(0, OK), (1, OK)] for i in range(n_ok)}
        women.update({f"R{i}": [(0, REPEATED), (0, OK), (1, OK)] for i in range(n_repeated)})
        women.update(others or {})
        return read_manifest(write_manifest(tmp_path, women))

    # No-implant exams with four views: 20 scorable and 1 repeated, 1 of 21, under 5%.
    within = repeated_view_limit(manifest_with(19, 1), min_cell=0)
    assert within[DECIDING]["no implant"] == {
        "exams with all four views present": 21, "of them, with a repeated view": 1,
        "share below the limit": True,
    }
    assert within[INFORMATION] == within[DECIDING]  # every woman here is paired
    assert within["paired women who lose their primary pair because of a repeated view"] == 0
    assert within["within the limit"] is True

    # 20 scorable and 2 repeated: 2 of 22 is over 5%.
    over = repeated_view_limit(manifest_with(18, 2), min_cell=0)
    assert over[DECIDING]["no implant"]["share below the limit"] is False
    assert over[DECIDING]["implant"]["share below the limit"] is True
    assert over["within the limit"] is False

    # Repeated views among women who are not paired do not decide; they are shown beside.
    unpaired = {f"U{i}": [(1, REPEATED), (1, OK)] for i in range(10)}
    beside = repeated_view_limit(manifest_with(19, 1, unpaired), min_cell=0)
    assert beside[DECIDING]["implant"]["share below the limit"] is True
    assert beside[INFORMATION]["implant"] == {
        "exams with all four views present": 40, "of them, with a repeated view": 10,
        "share below the limit": False,
    }
    assert beside["within the limit"] is True


def test_women_who_lose_their_pair_because_of_a_repeated_view_are_counted(tmp_path):
    women = {f"W{i}": [(0, OK), (1, OK)] for i in range(60)}
    women["lost-1"] = [(0, REPEATED), (1, OK)]     # would have a pair if the exam could be scored
    women["lost-2"] = [(1, OK), (0, REPEATED)]
    women["not-this"] = [(0, MISSING), (1, OK)]    # no pair, but not because of a repeated view
    women["kept"] = [(0, OK), (0, REPEATED), (1, OK)]  # still has a pair, by an earlier exam
    manifest = read_manifest(write_manifest(tmp_path, women))

    report = repeated_view_limit(manifest, min_cell=0)
    assert report["paired women who lose their primary pair because of a repeated view"] == 2
    assert report["fewer women than the limit"] is True
    assert report["within the limit"] is True  # 3 of 65 no-implant exams, under 5%

    stricter = repeated_view_limit(manifest, max_women=2, min_cell=0)
    assert stricter["fewer women than the limit"] is False
    assert stricter["within the limit"] is False


def test_counts_command_runs_on_a_made_up_dataset(tmp_path, capsys):
    manifest_path = make_synthetic_dataset(
        tmp_path, n_women=6, height=64, width=48,
        implant_patterns=["001", "110", "0101", "00", "11", "01"],
    )
    counts_main(["--manifest", str(manifest_path), "--min-cell", "0"])
    printed = capsys.readouterr().out
    report = json.loads(printed)

    assert report["manifest"]["exams in the manifest"] == 16
    assert report["pairing"]["paired women"] == 4
    assert report["pairing"]["paired women, by direction"] == {
        NO_IMPLANT_FIRST: 3, IMPLANT_FIRST: 1}
    assert sum(report["pairing"]["paired women with more than two runs, by direction"
                                 ].values()) == 1
    assert report["scorability"]["exams, by implant status"]["implant"]["scorable"] == 8
    assert report["scorability"]["exams, by implant status"]["no implant"]["scorable"] == 8
    assert "SYN-" not in printed and ".png" not in printed


def test_the_pairs_are_written_to_a_file_from_the_manifest_alone(tmp_path, capsys):
    import shutil

    from density_finetune import pairs
    from density_finetune.config import sha256_of

    # Three made-up women: no implant then implant; implant then none; implant throughout.
    manifest_path = make_synthetic_dataset(tmp_path / "data", n_women=3, height=64, width=48,
                                           implant_patterns=("001", "110", "11"),
                                           unit_patterns=("AAB", "AAA"), years_between_exams=2.0)
    shutil.rmtree(tmp_path / "data" / "images")       # no image is needed, so none is left

    pairs.main(["--manifest", str(manifest_path), "--output-dir", str(tmp_path / "pairs"),
                "--min-cell", "0"])
    printed = capsys.readouterr().out
    assert "SYN-" not in printed and str(tmp_path) not in printed
    record = json.loads(printed)
    assert record["pairing"]["paired women"] == 2
    assert record["pairing"]["paired women, by direction"] == {
        "no implant first": 1, "implant first": 1}

    written = tmp_path / "pairs" / "stays_on_data_machine" / "pairs.csv"
    assert record["pairs file"]["file sha256"] == sha256_of(written)
    assert record["manifest"]["file sha256"] == sha256_of(manifest_path)
    with open(written, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {"woman_key": "SYN-W0001", "direction": "no implant first", "runs": "2",
         "no_implant_exam_key": "SYN-W0001-E2", "implant_exam_key": "SYN-W0001-E3",
         "adjacent": "1", "no_pair_reason": "", "unit_model": "different",
         "detector_spacing": "same", "prior_breast_cancer": "same", "signed_years": "2.00",
         "moved_to_the_same_scale": "0", "primary_no_implant_exam_key": "SYN-W0001-E2",
         "primary_implant_exam_key": "SYN-W0001-E3", "in_primary_comparison": "1",
         "kept_out_reason": "", "primary_unit_model": "different",
         "primary_prior_breast_cancer": "same", "primary_signed_years": "2.00", "marked": ""},
        {"woman_key": "SYN-W0002", "direction": "implant first", "runs": "2",
         "no_implant_exam_key": "SYN-W0002-E3", "implant_exam_key": "SYN-W0002-E2",
         "adjacent": "1", "no_pair_reason": "", "unit_model": "same",
         "detector_spacing": "same", "prior_breast_cancer": "same", "signed_years": "-2.00",
         "moved_to_the_same_scale": "0", "primary_no_implant_exam_key": "SYN-W0002-E3",
         "primary_implant_exam_key": "SYN-W0002-E2", "in_primary_comparison": "1",
         "kept_out_reason": "", "primary_unit_model": "same",
         "primary_prior_breast_cancer": "same", "primary_signed_years": "-2.00", "marked": ""},
    ]
    assert record["pairing"]["pairs on the line without the pairs on two scales, by direction"] == {
        "no implant first": 1, "implant first": 1}
    assert record["pairing"]["original pairs, by model of unit and direction"][
        "no implant first"] == {"same": 0, "different": 1, "not known": 0}
    assert [path.name for path in (tmp_path / "pairs" / "export").iterdir()] == [
        "pairs_record.json"]

    with pytest.raises(FileExistsError):
        pairs.write_pairs(read_manifest(manifest_path), tmp_path / "pairs")


def test_the_pairs_file_leaves_out_exams_not_scorable_under_the_input_setting(tmp_path, capsys):
    """Four made-up paired women, each with two exams without an implant and
    then two with; images 64 high by 48 wide, and a setting whose crop is 64 by 40."""
    import numpy as np
    from PIL import Image

    from density_finetune import pairs
    from density_finetune.config import load_input_setting
    from density_finetune.preprocess import BRIGHT_BACKGROUND, SMALLER_THAN_INPUT
    from density_finetune.runrecord import RunStopped

    manifest_path = make_synthetic_dataset(tmp_path / "data", n_women=4, height=64, width=48,
                                           implant_patterns=("0011",))
    images = tmp_path / "data" / "images"
    setting_path = tmp_path / "small.toml"
    setting_path.write_text(
        'name = "small"\nimage_source = "made-up"\nimage_mode = "L"\nvalue_bits = 8\n'
        'limitation = "Limitation: made-up exams."\nflip_views = []\ncrop_horizontal = "left"\n'
        'smaller_image = "not scorable"\nstandardize = "after crop"\nheight = 64\nwidth = 40\n',
        encoding="utf-8")

    # Woman 1: an image of the no-implant exam of her pair is smaller than the crop.
    Image.fromarray(np.full((64, 30), 9, dtype=np.uint8)).save(images / "SYN-W0001-E2_L-CC.png")
    # Woman 2: an image of the implant exam of her pair is stored as its negative.
    path = images / "SYN-W0002-E3_R-MLO.png"
    Image.fromarray(255 - np.asarray(Image.open(path))).save(path)
    # Woman 3: an image of an exam outside her pair is half black, half white (unclear).
    halves = np.zeros((64, 48), dtype=np.uint8)
    halves[:, 24:] = 255
    Image.fromarray(halves).save(images / "SYN-W0003-E1_L-CC.png")

    arguments = ["--manifest", str(manifest_path), "--output-dir", str(tmp_path / "pairs"),
                 "--input-setting", str(setting_path), "--min-cell", "0"]
    pairs.main(arguments)
    printed = capsys.readouterr().out
    assert "SYN-" not in printed and str(tmp_path) not in printed
    record = json.loads(printed)
    assert record["limitation"] == "Limitation: made-up exams."
    assert record["input setting"]["name"] == "small"
    assert record["exams of the paired women checked against the setting"] == 16
    assert record["of them, not scorable under the setting, by reason and implant status"] == {
        BRIGHT_BACKGROUND: {"no implant": 0, "implant": 1},
        SMALLER_THAN_INPUT: {"no implant": 1, "implant": 0}}
    assert record["of them, with an image whose grey scale is unclear (prepared as stored)"] == 1
    assert record["exams of a primary pair with an image whose grey scale is unclear"] == 0
    moves = record["what the exams not scorable under the setting do to the primary pairs"]
    assert moves["(1) paired women with any such exam"] == 2
    assert moves["(2) of (1), women whose pair moves to another exam of the same run"] == 2
    assert moves["(3) of (1), women left with no primary pair"] == 0
    assert record["pairing"]["paired women with a primary pair, by direction"][
        "no implant first"] == {"pair adjacent in exam order": 2,
                                "pair not adjacent in exam order": 2}

    kept = tmp_path / "pairs" / "stays_on_data_machine"
    with open(kept / "pairs.csv", newline="", encoding="utf-8") as handle:
        rows = {row["woman_key"]: row for row in csv.DictReader(handle)}
    assert (rows["SYN-W0001"]["no_implant_exam_key"], rows["SYN-W0001"]["implant_exam_key"]) == (
        "SYN-W0001-E1", "SYN-W0001-E3")
    assert (rows["SYN-W0002"]["no_implant_exam_key"], rows["SYN-W0002"]["implant_exam_key"]) == (
        "SYN-W0002-E2", "SYN-W0002-E4")
    assert (rows["SYN-W0003"]["no_implant_exam_key"], rows["SYN-W0003"]["implant_exam_key"]) == (
        "SYN-W0003-E2", "SYN-W0003-E3")
    with open(kept / "not_scorable_under_the_setting.csv", newline="", encoding="utf-8") as handle:
        assert {row["exam_key"]: row["reason"] for row in csv.DictReader(handle)} == {
            "SYN-W0001-E2": SMALLER_THAN_INPUT, "SYN-W0002-E3": BRIGHT_BACKGROUND}
    # What the crop removes is measured for every exam of the paired women that can be
    # prepared: 16 exams less the two above. The made-up tissue fills the left 28 of 48
    # columns and the crop keeps 40, so nothing is removed.
    with open(kept / "crop_shares.csv", newline="", encoding="utf-8") as handle:
        shares = {row["exam_key"]: row for row in csv.DictReader(handle)}
    assert len(shares) == 14 and "SYN-W0001-E2" not in shares
    assert shares["SYN-W0004-E1"]["images_measured"] == "4"
    assert float(shares["SYN-W0004-E1"]["mean_share_removed"]) == 0.0
    crop = record["what the crop removes, by implant status"]
    assert crop[pairs.CROP_DIFFERS] is False
    assert crop["sentence that every result then carries"] is None
    assert crop["by view"]["L-CC"]["implant"] == {
        "images measured": 4, "images cut, percent": 0.0, "median share removed, percent": 0.0}

    # Woman 4 loses both of her implant exams: no pairs are written until a decision is made.
    for exam_key in ("SYN-W0004-E3", "SYN-W0004-E4"):
        Image.fromarray(np.full((64, 30), 9, dtype=np.uint8)).save(
            images / f"{exam_key}_L-CC.png")
    manifest, setting = read_manifest(manifest_path), load_input_setting(setting_path)
    with pytest.raises(RunStopped, match="1 paired woman"):
        pairs.write_pairs(manifest, tmp_path / "pairs-2", input_setting=setting)
    assert not (tmp_path / "pairs-2").exists()
    with pytest.raises(SystemExit, match="not fixed until a decision on these women is made"):
        pairs.main([*arguments[:2], "--output-dir", str(tmp_path / "pairs-2"), *arguments[4:]])
    record = pairs.write_pairs(manifest, tmp_path / "pairs-2", input_setting=setting, min_cell=0,
                               decided_on_women_left_without_a_pair=True)
    assert record["what the exams not scorable under the setting do to the primary pairs"][
        "(3) of (1), women left with no primary pair"] == 1
    assert record[
        "women left with no primary pair by such an exam: a decision was given"] is True
    assert record["pairing"]["paired women without a primary pair, by direction and reason"][
        "no implant first"]["no scorable exam in the second run"] == 1


def test_the_crop_is_said_to_differ_by_implant_status_by_the_rule_of_c3(tmp_path):
    """Six made-up paired women; the shares the crop removes are given by hand."""
    from density_finetune.pairs import CROP_DIFFERS, CROP_SENTENCE, crop_by_implant_status

    manifest_path = make_synthetic_dataset(tmp_path, n_women=6, height=8, width=8,
                                           implant_patterns=("01",))
    pairings = derive_pairings(read_manifest(manifest_path))
    flag = CROP_DIFFERS

    def shares(implant, no_implant):
        return {f"SYN-W000{n}-E{e}": {view: (implant if e == 2 else no_implant)[n - 1]
                                      for view in VIEWS}
                for n in range(1, 7) for e in (1, 2)}

    # No image is cut on either side, and the medians are 1.5 points apart: no difference.
    same = crop_by_implant_status(
        pairings, shares([0.005] * 6, [0.0] * 6) | {}, min_cell=0)
    assert same[flag] is False and same["sentence that every result then carries"] is None
    # One implant image in six is cut (16.7 points more than none in six): it differs.
    cut = crop_by_implant_status(pairings, shares([0.2] + [0.0] * 5, [0.0] * 6), min_cell=0)
    assert cut[flag] is True and cut["sentence that every result then carries"] == (
        "The model's input is a fixed window; it removed more of the breast picture from "
        "implant exams than from the same women's other exams, so the difference found may "
        "partly reflect the window.")
    assert cut["by view"]["R-MLO"]["implant minus no implant, percentage points"] == {
        "images cut": 16.7, "median share removed": 0.0}
    # One image of six is cut. With a minimum cell of 5 its share is a share beside its count
    #: in words, and the difference of the two shares is not given. The
    # rule itself is read on the numbers as they are.
    masked = crop_by_implant_status(pairings, shares([0.2] + [0.0] * 5, [0.0] * 6), min_cell=5)
    assert masked[flag] is True
    view = masked["by view"]["R-MLO"]
    assert view["implant"]["images measured"] == 6
    assert view["implant"]["images cut, percent"] == "fewer than 5 of 6"
    assert view["no implant"]["images cut, percent"] == 0.0
    assert view["implant minus no implant, percentage points"] == {
        "images cut": "not given: one of the two shares is given in words",
        "median share removed": "not given: one of the two medians is not given"}
    # Six images are fewer than the ten a median needs.
    assert view["implant"]["median share removed, percent"] == (
        "not given: needs 10 images measured or more")
    # All images are cut on both sides, and the median share differs by 3 points: it differs.
    more = crop_by_implant_status(pairings, shares([0.08] * 6, [0.05] * 6), min_cell=0)
    assert more[flag] is True
    assert more["by view"]["L-CC"]["implant"]["median share removed, percent"] == 8.0
    # The rule applies in either direction: the sentence names the side that is cut more.
    other = crop_by_implant_status(pairings, shares([0.05] * 6, [0.08] * 6), min_cell=0)
    assert other[flag] is True
    assert other["sentence that every result then carries"] == CROP_SENTENCE.format(
        more="exams without an implant")
    # More images cut on one side and a larger median on the other: the third sentence
    #.
    mixed = crop_by_implant_status(
        pairings, shares([0.02] * 6, [0.0] * 3 + [0.2] * 3), min_cell=0)
    assert mixed[flag] is True
    assert mixed["sentence that every result then carries"] == (
        "The model's input is a fixed window; it removed different amounts of the breast "
        "picture from implant exams and from the same women's exams without an implant, more "
        "from one in some views and more from the other in others, so the difference found may "
        "partly reflect the window.")
    assert same["the side cut more, over the views and measures that pass a limit"] == (
        "neither: no view and measure passes a limit")
    assert other["the side cut more, over the views and measures that pass a limit"] == (
        "exams without an implant")
    # It is read on the pairs of the headline: every original pair.
    assert same["among"] == "the exams of the pairs of the headline: every original pair"
    assert crop_by_implant_status(pairings[:0], {}, min_cell=0)["by view"]["L-CC"]["implant"] == {
        "images measured": 0}


def test_the_spacing_column_is_named_on_the_command_line_and_blanks_have_their_own_line(
        tmp_path, capsys):
    """Four made-up women, each with one exam without an implant and then one with."""
    from density_finetune import pairs

    manifest_path = make_synthetic_dataset(tmp_path / "data", n_women=4, height=8, width=8,
                                           implant_patterns=("01",))

    def change(rows):
        for row in rows:
            row["detector_spacing"] = ""                       # blank on every exam
            woman, implant = row["woman_key"], row["implant"] == "1"
            row["imager_spacing"] = (
                "0.085" if woman == "SYN-W0002" and implant          # differs within the pair
                else "" if woman == "SYN-W0003" and implant          # blank at one exam
                else ("0.070" if row["view"] == "L-CC" else "0.085")  # the images disagree
                if woman == "SYN-W0004" and not implant
                else "0.070")
    rewrite(manifest_path, change)

    # From the default column every spacing is blank: no pair is kept out, and all four pairs
    # stand on the line of pairs whose spacing is not known.
    blank = ("pairs on the line without the pairs on two scales with the detector spacing not "
             "known (blank or mixed at either exam), by direction")
    by_spacing = ("original pairs, by whether the two exams are on the same scale, "
                  "and direction")
    counts = pairing_counts(derive_pairings(read_manifest(manifest_path)), min_cell=0)
    assert counts[blank] == {"no implant first": 4, "implant first": 0}
    assert counts["pairs on the line without the pairs on two scales, by direction"]["no implant first"] == 4

    pairs.main(["--manifest", str(manifest_path), "--output-dir", str(tmp_path / "pairs"),
                "--spacing-column", "imager_spacing", "--min-cell", "0"])
    record = json.loads(capsys.readouterr().out)
    assert record["detector spacing read from the manifest column"] == "imager_spacing"
    assert record["pairing"][by_spacing]["no implant first"] == {
        "same": 1, "different": 1, "not known": 2}
    assert record["pairing"][blank] == {"no implant first": 2, "implant first": 0}
    assert record["pairing"]["pairs on the line without the pairs on two scales, by direction"][
        "no implant first"] == 3
    assert record["pairing"]["pairs not on the line without the pairs on two scales, by direction and reason"][
        "no implant first"]["the detector spacing differs between the two exams"] == 1
    with open(tmp_path / "pairs" / "stays_on_data_machine" / "pairs.csv", newline="",
              encoding="utf-8") as handle:
        assert [row["detector_spacing"] for row in csv.DictReader(handle)] == [
            "same", "different", "not known", "not known"]

    with pytest.raises(SystemExit, match="no column named pixel_spacing"):
        pairs.main(["--manifest", str(manifest_path), "--output-dir", str(tmp_path / "pairs-2"),
                    "--spacing-column", "pixel_spacing"])
    counts_main(["--manifest", str(manifest_path), "--spacing-column", "imager_spacing",
                 "--min-cell", "0"])
    assert json.loads(capsys.readouterr().out)["pairing"][by_spacing]["no implant first"][
        "different"] == 1


def test_two_spacings_are_on_the_same_scale_when_they_agree_to_within_two_percent():
    from density_finetune.pairing import same_scale

    assert same_scale("0.070", "0.07") == "same"
    assert same_scale("0.070", "0.0713") == "same"            # 1.8% of the larger
    assert same_scale("0.070", "0.072") == "different"        # 2.8%
    assert same_scale("0.070", "0.085") == "different"
    assert same_scale("0.070", "0.065") == "different"
    # Anything that is not one number is not comparable, and is not read as agreement.
    assert same_scale("0.07x0.085", "0.07x0.085") == "not known"
    assert same_scale("0.07x0.085", "0.07") == "not known"
    assert same_scale("mixed", "0.07") == "not known" and same_scale("0", "0") == "not known"
    assert same_scale(None, "0.070") == "not known" and same_scale("0.070", None) == "not known"
    assert same_scale("0.070", "0.085", within=0.25) == "same"


def test_a_pair_on_two_scales_moves_to_exams_on_the_same_scale_if_the_woman_has_them(
        tmp_path, capsys):
    """Moving a pair to the same scale. Five made-up women with the implant first: three exams with an implant, then
    three without (E1 to E6). The original pair is E3 with E4."""
    from density_finetune import pairs
    from density_finetune.pairing import SPACING_DIFFERS

    manifest_path = make_synthetic_dataset(tmp_path / "data", n_women=5, height=8, width=8,
                                           implant_patterns=("111000",),
                                           unit_patterns=("AAABBB",), years_between_exams=1.0)
    coarse = {
        "SYN-W0001": ("E4",),                 # moves to E3 with E5: one exam skipped
        "SYN-W0002": ("E4", "E5", "E6"),      # no two exams on one scale: stays, kept out
        "SYN-W0003": ("E3", "E4"),            # E2 with E5 skips two exams in all
        "SYN-W0004": ("E3",),                 # a tie (E2 with E4, E3... ) is not possible here:
                                              # E2 with E4 skips one exam, in the first run
        "SYN-W0005": (),                      # on one scale throughout: stays as it is
    }

    def change(rows):
        for row in rows:
            exam = row["exam_key"].rsplit("-", 1)[1]
            row["detector_spacing"] = ""
            row["imager"] = "0.085" if exam in coarse[row["woman_key"]] else "0.070"
            row["doubt"] = "1" if row["woman_key"] == "SYN-W0001" and exam == "E2" else "0"
            if row["woman_key"] == "SYN-W0003" and exam in ("E3", "E4"):
                row["imager"] = "0.085" if exam == "E3" else "0.100"
    rewrite(manifest_path, change)

    manifest = read_manifest(manifest_path, spacing_column="imager")
    by_woman = {p.woman_key[-1]: p for p in derive_pairings(manifest)}

    def first(p):
        return p.implant_exam.exam_key[-2:], p.no_implant_exam.exam_key[-2:]

    def primary(p):
        return p.primary_implant_exam.exam_key[-2:], p.primary_no_implant_exam.exam_key[-2:]

    # The original pair is never changed.
    assert all(first(p) == ("E3", "E4") for p in by_woman.values())
    assert by_woman["1"].moved and primary(by_woman["1"]) == ("E3", "E5")
    assert by_woman["1"].in_primary_comparison and by_woman["1"].detector_spacing == "different"
    assert by_woman["1"].primary_signed_years == -2.0 and by_woman["1"].signed_years == -1.0
    assert not by_woman["2"].moved and primary(by_woman["2"]) == ("E3", "E4")
    assert by_woman["2"].left_out_of_primary == (SPACING_DIFFERS,)
    # E3 and E4 are each on a scale of their own: the nearest two on one scale are E2 and E5.
    assert by_woman["3"].moved and primary(by_woman["3"]) == ("E2", "E5")
    assert by_woman["4"].moved and primary(by_woman["4"]) == ("E2", "E4")
    assert not by_woman["5"].moved and by_woman["5"].in_primary_comparison
    # The moved pair joins units of two models here; the line by unit reads the moved pair.
    assert by_woman["1"].primary_unit_model == "different"

    # On a tie in the exams skipped in all, the pair that skips fewer in the first run is taken.
    def tie(rows):
        for row in rows:
            if row["woman_key"] == "SYN-W0005":
                exam = row["exam_key"].rsplit("-", 1)[1]
                row["imager"] = {"E2": "0.085", "E3": "0.070", "E4": "0.085",
                                 "E5": "0.070"}.get(exam, "0.100" if exam == "E1" else "0.200")
    rewrite(manifest_path, tie)
    manifest = read_manifest(manifest_path, spacing_column="imager")
    fifth = [p for p in derive_pairings(manifest) if p.woman_key == "SYN-W0005"][0]
    # E2 with E4 and E3 with E5 each skip one exam; E3 with E5 skips none in the first run.
    assert fifth.moved and primary(fifth) == ("E3", "E5")
    # Without the rule the pair stays and is kept out.
    kept = [p for p in derive_pairings(manifest, move_to_same_scale=False)
            if p.woman_key == "SYN-W0005"][0]
    assert not kept.moved and kept.left_out_of_primary == (SPACING_DIFFERS,)

    pairs.main(["--manifest", str(manifest_path), "--output-dir", str(tmp_path / "pairs"),
                "--spacing-column", "imager", "--mark-column", "doubt", "--min-cell", "0"])
    printed = capsys.readouterr().out
    assert "SYN-" not in printed
    record = json.loads(printed)
    assert record["rules applied to the pairs"] == {
        "two exams are on the same scale when their spacings agree to within": 0.02,
        "a pair on two scales moves to two exams of the woman on the same scale": True,
        "a pair whose exams differ in the flag for prior breast cancer is kept out of the "
        "line without the pairs on two scales": False}
    counts = record["pairing"]
    assert counts["pairs moved to other exams of the woman, on the same scale, "
                  "by direction"] == {"no implant first": 0, "implant first": 4}
    assert counts["pairs on the line without the pairs on two scales, by direction"] == {
        "no implant first": 0, "implant first": 4}
    assert counts["pairs not on the line without the pairs on two scales, by direction and reason"][
        "implant first"][SPACING_DIFFERS] == 1
    assert counts["original pairs, by whether the two exams are on the same scale, "
                  "and direction"]["implant first"] == {"same": 0, "different": 5, "not known": 0}
    assert record["women marked"] == {
        "manifest column": "doubt",
        "paired women marked, by direction": {"no implant first": 0, "implant first": 1},
        "of them, on the line without the pairs on two scales": 1}
    with open(tmp_path / "pairs" / "stays_on_data_machine" / "pairs.csv", newline="",
              encoding="utf-8") as handle:
        rows = {row["woman_key"][-1]: row for row in csv.DictReader(handle)}
    assert (rows["1"]["implant_exam_key"], rows["1"]["no_implant_exam_key"]) == (
        "SYN-W0001-E3", "SYN-W0001-E4")
    assert (rows["1"]["primary_implant_exam_key"], rows["1"]["primary_no_implant_exam_key"],
            rows["1"]["moved_to_the_same_scale"], rows["1"]["marked"]) == (
        "SYN-W0001-E3", "SYN-W0001-E5", "1", "1")
    assert (rows["2"]["moved_to_the_same_scale"], rows["2"]["in_primary_comparison"],
            rows["2"]["marked"]) == ("0", "0", "0")

    pairs.main(["--manifest", str(manifest_path), "--output-dir", str(tmp_path / "pairs-kept"),
                "--spacing-column", "imager", "--do-not-move-pairs", "--min-cell", "0"])
    kept = json.loads(capsys.readouterr().out)
    assert kept["pairing"]["pairs on the line without the pairs on two scales, by direction"]["implant first"] == 0
    assert kept["women marked"] == "none: no mark column was named"
    with pytest.raises(SystemExit, match="no column named mark"):
        pairs.main(["--manifest", str(manifest_path), "--output-dir", str(tmp_path / "pairs-3"),
                    "--mark-column", "mark"])


def test_what_the_manifest_leaves_out_and_what_keeps_a_pair_out_of_the_primary_comparison(tmp_path):
    """Four made-up women, each with two exams without an implant and then two with."""
    from density_finetune.manifest import LEFT_OUT
    from density_finetune.pairing import CANCER_FLAG_DIFFERS, SPACING_DIFFERS

    manifest_path = make_synthetic_dataset(tmp_path, n_women=4, height=64, width=48,
                                           implant_patterns=("0011",))

    def change(rows):
        for row in rows:
            exam = row["exam_key"]
            if exam == "SYN-W0001-E3":            # the manifest leaves her first implant exam out
                row["left_out"] = "partial view flag"
            if exam == "SYN-W0002-E3":            # another detector spacing at the implant exam
                row["detector_spacing"] = "0.085"
            if exam == "SYN-W0003-E3":            # the cancer flag appears with the implant
                row["prior_breast_cancer"] = "1"
            if exam == "SYN-W0004-E2":            # not known: her images disagree on the unit
                row["unit_model"] = "mixed"
            if exam == "SYN-W0004-E3":
                row["years_from_first_exam"] = ""

    rewrite(manifest_path, change)
    manifest = read_manifest(manifest_path)
    left_out = [exam for exam in manifest.all_exams if exam.not_scorable == LEFT_OUT]
    assert [exam.exam_key for exam in left_out] == ["SYN-W0001-E3"] and left_out[0].seen
    table = manifest.scorability_table()
    assert table["exams, by implant status"]["implant"]["left out in the manifest"] == 1
    assert table["exams left out in the manifest, by the reason it gives"] == {
        "partial view flag": 1}

    # The cancer flag marks a pair and keeps it in the primary comparison, unless the named
    # setting is on (decided on 2026-12-08 for the class project).
    marked = {p.woman_key: p for p in derive_pairings(manifest)}["SYN-W0003"]
    assert marked.in_primary_comparison and marked.prior_breast_cancer == "different"
    as_decided = pairing_counts(derive_pairings(manifest), min_cell=0)
    # All four: the second woman's pair moved to her second implant exam, on the same scale.
    assert as_decided["pairs on the line without the pairs on two scales, by direction"]["no implant first"] == 4
    assert as_decided["original pairs whose two exams differ in the flag for "
                      "prior breast cancer, by direction"]["no implant first"] == 1

    by_woman = {p.woman_key: p for p in derive_pairings(
        manifest, cancer_flag_keeps_out=True, move_to_same_scale=False)}
    # The exam left out is passed over: the pair takes the next scorable exam of that run, and
    # the pair is then not adjacent, because an exam lies between.
    first = by_woman["SYN-W0001"]
    assert (first.no_implant_exam.exam_key, first.implant_exam.exam_key) == (
        "SYN-W0001-E2", "SYN-W0001-E4")
    assert first.adjacent is False and first.in_primary_comparison and first.signed_years == 3.0
    assert by_woman["SYN-W0002"].left_out_of_primary == (SPACING_DIFFERS,)
    assert by_woman["SYN-W0003"].left_out_of_primary == (CANCER_FLAG_DIFFERS,)
    assert not by_woman["SYN-W0002"].in_primary_comparison
    # What is not known keeps no pair out, and is counted as not known.
    fourth = by_woman["SYN-W0004"]
    assert fourth.in_primary_comparison and fourth.unit_model == "not known"
    assert fourth.signed_years is None

    counts = pairing_counts(list(by_woman.values()), min_cell=0)
    assert counts["pairs on the line without the pairs on two scales, by direction"] == {
        "no implant first": 2, "implant first": 0}
    assert counts["pairs not on the line without the pairs on two scales, by direction and reason"][
        "no implant first"] == {SPACING_DIFFERS: 1, CANCER_FLAG_DIFFERS: 1}
    assert counts["original pairs, by model of unit and direction"][
        "no implant first"] == {"same": 3, "different": 0, "not known": 1}

    def bad_values(rows):
        rows[0]["years_from_first_exam"] = "soon"
        rows[5]["prior_breast_cancer"] = "yes"

    rewrite(manifest_path, bad_values)
    with pytest.raises(ManifestError, match="years_from_first_exam.*prior_breast_cancer|"
                                            "prior_breast_cancer.*years_from_first_exam"):
        read_manifest(manifest_path)
