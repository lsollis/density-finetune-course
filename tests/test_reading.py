"""Tests of the reading stage, on made-up exams with made-up outputs. No model is run.

Eight made-up paired women are the test set: five with no implant first (two exams without,
then one with) and three with the implant first (two exams with, then one without). Two more
women never have an implant and are the development set.

The made-up pretrained outputs follow a rule that the tests can check by hand: every exam
without an implant scores 2.0; an implant adds 0.3; and time adds 0.1 a year, the two exams of
a pair being two years apart. So the difference, implant exam minus no-implant exam, is 0.5
where the implant exam is the later one and 0.1 where it is the earlier one.
"""

import csv
import json

import pytest

from density_finetune import comparison, pairs, reading
from density_finetune.config import sha256_of
from density_finetune.manifest import read_manifest
from density_finetune.runrecord import code_version
from density_finetune.synthetic import make_synthetic_dataset, write_made_up_run
from density_finetune.yardstick import main as yardstick_main

FIRST, SECOND = "no implant first", "implant first"
BALANCED = "average of the two direction means"
HALF = f"half the difference of the direction means ({FIRST} minus {SECOND})"
SHIFT = "shift in score (implant exam minus no-implant exam)"
ALL_WOMEN = reading.ALL_WOMEN
PRIMARY = reading.WITHOUT_TWO_SCALES
SAME_UNIT = reading.SAME_UNIT
DIFFERENT_UNITS = reading.DIFFERENT_UNITS + reading.HOLDS_TWO_SCALES
PATTERNS = ["001"] * 5 + ["110"] * 3 + ["000"] * 2
SETTING = (
    'name = "small"\nimage_source = "made-up"\nimage_mode = "L"\nvalue_bits = 8\n'
    'limitation = "Limitation: made-up exams."\nflip_views = []\ncrop_horizontal = "left"\n'
    'smaller_image = "not scorable"\nstandardize = "after crop"\nheight = 64\nwidth = 48\n')


def rewrite(manifest_path, change):
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    change(rows)
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def made_up_scores(manifest_path, implant_adds=0.3):
    """The rule in the heading of this file, for every exam of the manifest."""
    scores = {}
    for exam in read_manifest(manifest_path).exams:
        if exam.set == "development":
            # Two women: 2.0, 2.2, 2.5 and 3.0, 2.9, 2.9.
            scores[exam.exam_key] = {"SYN-W0009": (2.0, 2.2, 2.5), "SYN-W0010": (3.0, 2.9, 2.9)}[
                exam.woman_key][exam.exam_order - 1]
        else:
            scores[exam.exam_key] = round(
                2.0 + 0.1 * exam.years_from_first_exam + implant_adds * exam.implant, 6)
    return scores


def decision_text(pairs_checksum, setting_checksum, yardstick_checksum, extra=""):
    return f'''
[decision]
date = "2026-12-08"
decided_by = "made-up"
[analysis_plan]
plan_commit = "made-up"
[input_setting]
name = "small"
file_sha256 = "{setting_checksum}"
code_commit = "made-up"
review_note = "made-up note"
[pairs_file]
file_sha256 = "{pairs_checksum}"
women_in_the_headline = "8"
women_moved = "0"
women_without_the_pairs_on_two_scales = "0"
[headline]
line = "all women"
sentence = "A made-up sentence for the headline."
[yardstick]
precision_floor = "0.2121"
groups = "set development alone"
record_sha256 = "{yardstick_checksum}"
one_category_check = "made-up"
[reading_stage]
code_commit = "{code_version()["commit"]}"
bootstrap_seed = 11
[limitations]
sentences = ["Limitation: made-up exams.", "A second made-up sentence."]
[statement]
no_output_seen = "No output on a paired woman was seen before this record was complete."
{extra}
'''


@pytest.fixture
def stage(tmp_path):
    """A manifest, a pairs folder, three made-up models, a yardstick, and a decision record."""
    manifest_path = make_synthetic_dataset(
        tmp_path / "data", n_women=10, height=64, width=48, implant_patterns=PATTERNS,
        unit_patterns=("AAB", "AAA"), years_between_exams=2.0)

    def change(rows):
        for row in rows:
            row["set"] = "development" if row["woman_key"] in ("SYN-W0009", "SYN-W0010") else "test"
    rewrite(manifest_path, change)
    setting_path = tmp_path / "small.toml"
    setting_path.write_text(SETTING, encoding="utf-8")
    setting_checksum = sha256_of(setting_path)

    pairs.write_pairs(read_manifest(manifest_path), tmp_path / "pairs", min_cell=0,
                      manifest_sha256=sha256_of(manifest_path),
                      input_setting=pairs.load_input_setting(setting_path))
    pairs_checksum = sha256_of(tmp_path / "pairs" / "stays_on_data_machine" / "pairs.csv")

    def run(name, weights, implant_adds):
        return write_made_up_run(tmp_path / name, manifest_path,
                                 made_up_scores(manifest_path, implant_adds), weights=weights,
                                 setting_name="small", setting_sha256=setting_checksum,
                                 limitation="Limitation: made-up exams.")

    runs = {"pretrained": run("run-pretrained", "weights-0", 0.3),
            "fc:1": run("run-fc-1", "weights-1", 0.4),      # this seed's implant adds 0.4
            "fc:2": run("run-fc-2", "weights-2", 0.6)}      # and this one's 0.6
    yardstick_main(["--manifest", str(manifest_path), "--run", str(runs["pretrained"]),
                    "--output-dir", str(tmp_path / "yardstick"), "--min-cell", "0"])
    yardstick_checksum = sha256_of(tmp_path / "yardstick" / "export" / "yardstick_record.json")

    fine_tuned = '''
[fine_tuned]
split_table_sha256 = "made-up"
[[fine_tuned.runs]]
variant = "fc"
seed = 1
weights_sha256 = "weights-1"
training_setting_sha256 = "made-up"
[[fine_tuned.runs]]
variant = "fc"
seed = 2
weights_sha256 = "weights-2"
training_setting_sha256 = "made-up"
'''
    decision_path = tmp_path / "decision.toml"
    decision_path.write_text(
        decision_text(pairs_checksum, setting_checksum, yardstick_checksum, fine_tuned),
        encoding="utf-8")

    def arguments(output, models=("pretrained", "fc:1", "fc:2"), decision=decision_path):
        found = ["--manifest", str(manifest_path), "--pairs", str(tmp_path / "pairs"),
                 "--yardstick", str(tmp_path / "yardstick"), "--decision-record", str(decision),
                 "--output-dir", str(tmp_path / output), "--draws", "400", "--min-cell", "0"]
        for name in models:
            found += ["--model", name, str(runs[name])]
        return found

    return {"tmp": tmp_path, "manifest": manifest_path, "runs": runs, "arguments": arguments,
            "checksums": (pairs_checksum, setting_checksum, yardstick_checksum),
            "decision": decision_path}


def test_the_paired_comparison_gives_the_expected_values_on_a_made_up_case(stage, capsys):
    capsys.readouterr()
    reading.main(stage["arguments"]("reading"))
    printed = capsys.readouterr().out
    assert "SYN-" not in printed and str(stage["tmp"]) not in printed
    record = json.loads(printed)

    # What every table carries.
    assert record["limitation"] == "Limitation: made-up exams."
    assert record["sentences of limitation in force, from the decision record"] == [
        "Limitation: made-up exams.", "A second made-up sentence."]
    assert record["intervals"]["seed"] == 11 and record["intervals"]["draws"] == 400
    assert record["yardstick"]["the precision floor"]["value"] == pytest.approx(0.2121)
    assert record["women"]["on the line without the pairs on two scales, by direction"] == {FIRST: 5, SECOND: 3}

    lines = record["results, by model"]["pretrained"]["paired comparison, by line"]
    # The lines of the comparison: all women; the primary comparison; same unit; different units.
    assert {ALL_WOMEN, PRIMARY, SAME_UNIT,
            DIFFERENT_UNITS} <= set(lines)
    shift = lines[PRIMARY][SHIFT]
    # Half of 0.5 plus half of 0.1: the implant's 0.3, with time taken out.
    assert shift[BALANCED] == {"estimate": 0.3, "interval, 95%": [0.3, 0.3]}
    assert shift["mean by direction"][FIRST]["estimate"] == 0.5
    assert shift["mean by direction"][SECOND]["estimate"] == 0.1
    # Half the difference is what time adds over the two years between the exams.
    assert shift[HALF]["estimate"] == 0.2
    # The plain mean keeps part of the time: (5 x 0.5 + 3 x 0.1) / 8.
    assert shift["plain mean over all women"]["estimate"] == 0.35
    line = shift[reading.LINE_YEARS]
    assert line["value at zero"]["estimate"] == pytest.approx(0.3)
    assert line["slope"]["estimate"] == pytest.approx(0.1)
    assert lines[ALL_WOMEN][SHIFT][BALANCED]["estimate"] == 0.3
    # Odd-numbered women change unit between the second and the third exam.
    assert lines[DIFFERENT_UNITS]["women, by direction"] == {
        FIRST: 3, SECOND: 1}
    assert lines[SAME_UNIT]["women, by direction"] == {
        FIRST: 2, SECOND: 2}

    # The shift measured against the reference: computed here from the manifest.
    manifest = read_manifest(stage["manifest"])
    reference = {exam.exam_key: exam.density_reference + 1 for exam in manifest.exams}
    expected = {FIRST: [], SECOND: []}
    for n in range(1, 9):
        woman = f"SYN-W{n:04d}"
        implant, other = (f"{woman}-E3", f"{woman}-E2") if n <= 5 else (f"{woman}-E2", f"{woman}-E3")
        expected[FIRST if n <= 5 else SECOND].append(
            (0.5 if n <= 5 else 0.1) - (reference[implant] - reference[other]))
    against = lines[PRIMARY]["shift in score minus reference category"]
    # Four places.
    assert against[BALANCED]["estimate"] == round(
        (sum(expected[FIRST]) / 5 + sum(expected[SECOND]) / 3) / 2, 4)
    low, high = against[BALANCED]["interval, 95%"]
    assert low <= against[BALANCED]["estimate"] <= high

    # Asked after the first reading: the standard deviation of the shift by direction (every
    # woman of a direction has the same made-up shift), the kappa on implant exams minus the
    # kappa on no-implant exams of the test women, and the shift minus the reference on the
    # line of all exams. The record says that they were added.
    from density_finetune.estimates import SD_BY_DIRECTION
    assert shift[SD_BY_DIRECTION] == {FIRST: 0.0, SECOND: 0.0}
    assert len(record["added after the first reading (2026-12-08)"]) == 3
    between = record["results, by model"]["pretrained"]["agreement with the radiologist's call"][
        reading.KAPPA_BETWEEN_PARTS]
    assert set(between) >= {"women drawn", "estimate"}
    on_all_exams = record["results, by model"]["pretrained"]["paired comparison, by line"][
        reading.ALL_EXAMS][reading.LINE_8_AGAINST_REFERENCE]
    assert on_all_exams["women with a reference at an exam of each kind, by direction"] == {
        FIRST: 5, SECOND: 3}
    assert isinstance(on_all_exams[BALANCED]["estimate"], float)

    # All exams of each woman: both exams of the first run enter, a year apart on average.
    every = record["results, by model"]["pretrained"]["paired comparison, by line"][
        reading.ALL_EXAMS]
    assert every["shift in score (mean over her implant exams minus mean over her no-implant "
                 "exams)"][BALANCED]["estimate"] == pytest.approx(0.3)

    # The fine-tuned variant: its two seeds together, and against the pretrained model.
    tuned = record["results, by model"]["fc"]
    assert tuned["seeds"] == ["fc:1", "fc:2"]
    shift = tuned["paired comparison, by line"][PRIMARY][SHIFT][BALANCED]
    assert shift["estimate"] == pytest.approx(0.5)                 # the mean of 0.4 and 0.6
    assert shift["lowest and highest of the seeds"] == [0.4, 0.6]
    assert tuned["paired comparison, by line"][PRIMARY][
        "shift in score, this variant minus the pretrained model"][BALANCED] == {
            "estimate": 0.2, "interval, 95%": [0.2, 0.2]}

    # Agreement with the radiologist's call, by woman, and the verdict words.
    agreement = record["results, by model"]["pretrained"]["agreement with the radiologist's call"]
    assert agreement["implant exams of the test women"]["women"] == 8
    assert agreement["implant exams of the test women"]["exams"] == 5 + 3 * 2
    assert agreement["no-implant exams of the test women"]["exams"] == 5 * 2 + 3
    assert agreement["exams of the development women"]["women"] == 2
    # The verdict: the three differences in kappa side by side, each with its interval
    # and its word, and a sentence for each kind of exam without an implant.
    words = tuned[reading.K5_WORDS]
    differences = words[reading.KAPPA_DIFFERENCE]
    assert list(differences) == [reading.IMPLANT_EXAMS, *reading.NO_IMPLANT_EXAMS]
    for name, difference in differences.items():
        assert {"estimate", "interval, 95%", "word"} <= set(difference)
    assert differences[reading.IMPLANT_EXAMS]["word"] in (
        reading.IMPROVED, reading.LOWER, reading.NOT_DETERMINED)
    for name in reading.NO_IMPLANT_EXAMS:
        assert differences[name]["word"] in (reading.FELL, reading.NO_FALL,
                                             reading.NOT_DETERMINED)
    assert list(words[reading.REPORT_SAYS]) == [
        f"with the {name}" for name in reading.NO_IMPLANT_EXAMS]

    # The headline and the order of the lines.
    assert record["headline"]["line"] == ALL_WOMEN
    assert record["headline"]["the sentence that goes with it, from the decision "
                              "record"] == "A made-up sentence for the headline."
    assert record["headline"][
        "every pair of the headline is two exams next to each other in exam order"] is True
    assert list(lines) == [
        ALL_WOMEN, PRIMARY, SAME_UNIT, DIFFERENT_UNITS, reading.WITHOUT_CANCER_FLAG,
        reading.WITHOUT_MORE_RUNS, reading.ALL_EXAMS]
    assert reading.LINE_YEARS not in every[
        "shift in score (mean over her implant exams minus mean over her no-implant exams)"]

    # The shares taken from the table of predicted categories, as the mean over seeds for a variant.
    shares = tuned["paired comparison, by line"][ALL_WOMEN][reading.SHARES]
    assert set(shares) == {"all women of the line", FIRST, SECOND}
    for word in reading.MOVES:
        share = shares["all women of the line"][word]
        low, high = share["lowest and highest of the seeds"]
        assert low <= share["estimate"] <= high
    assert sum(shares[FIRST][word]["estimate"] for word in reading.MOVES) == pytest.approx(
        1.0, abs=1e-3)
    assert "lowest and highest of the seeds" not in lines[ALL_WOMEN][reading.SHARES][
        "all women of the line"]["the same"]
    assert (stage["tmp"] / "reading" / "export" / "reading_record.json").is_file()


def test_the_shift_is_set_against_the_share_the_crop_removes(stage, capsys):
    """The made-up crop removes nothing, so the first reading has no line. Then the
    shares are written by hand: woman k loses k hundredths more at her implant exam."""
    import numpy as np

    only = ("pretrained",)
    capsys.readouterr()
    reading.main(stage["arguments"]("no-spread", only))
    record = json.loads(capsys.readouterr().out)
    assert record["the share the crop removes"] == "read from the pairs folder"
    assert record["results, by model"]["pretrained"]["paired comparison, by line"][PRIMARY][
        SHIFT][reading.LINE_CROP] == "not given: too few women with the number, or no spread in it"

    shares_path = stage["tmp"] / "pairs" / "stays_on_data_machine" / "crop_shares.csv"
    with open(shares_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    manifest = {exam.exam_key: exam for exam in read_manifest(stage["manifest"]).exams}
    for row in rows:
        exam = manifest[row["exam_key"]]
        woman = int(exam.woman_key[-2:])
        row["mean_share_removed"] = f"{0.01 * woman if exam.implant else 0.0:.6f}"
    with open(shares_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reading.main(stage["arguments"]("with-crop", only))
    record = json.loads(capsys.readouterr().out)
    line = record["results, by model"]["pretrained"]["paired comparison, by line"][PRIMARY][
        SHIFT][reading.LINE_CROP]
    x = 0.01 * np.arange(1, 9)
    y = np.array([0.5] * 5 + [0.1] * 3)
    slope, at_zero = np.polyfit(x, y, 1)
    assert line["women with the number"] == 8
    # The slope and the value at zero, each to four places.
    assert line["slope"]["estimate"] == round(slope, 4)
    assert line["value at zero"]["estimate"] == round(at_zero, 4)


def test_the_stage_stops_without_the_yardstick_or_the_decision_record(stage):
    tmp = stage["tmp"]
    pairs_checksum, setting_checksum, yardstick_checksum = stage["checksums"]
    only = ("pretrained",)

    with pytest.raises(SystemExit, match="decision record was not found"):
        reading.main(stage["arguments"]("r1", only, decision=tmp / "none.toml"))
    # An entry left empty.
    partial = tmp / "partial.toml"
    partial.write_text(
        decision_text(pairs_checksum, setting_checksum, yardstick_checksum)
        .replace('no_output_seen = "No output on a paired woman was seen before this record '
                 'was complete."', 'no_output_seen = ""'), encoding="utf-8")
    with pytest.raises(SystemExit, match=r'statement\.no_output_seen') as stopped:
        reading.main(stage["arguments"]("r2", only, decision=partial))
    assert "statement.no_output_seen" in str(stopped.value)
    # A checksum that does not match the file the stage reads.
    wrong = tmp / "wrong.toml"
    wrong.write_text(decision_text("0" * 64, setting_checksum, yardstick_checksum),
                     encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match what this stage reads: the pairs file"):
        reading.main(stage["arguments"]("r3", only, decision=wrong))
    # Fine-tuned models need their entries too.
    plain = tmp / "plain.toml"
    plain.write_text(decision_text(pairs_checksum, setting_checksum, yardstick_checksum),
                     encoding="utf-8")
    with pytest.raises(SystemExit, match="fine_tuned.split_table_sha256"):
        reading.main(stage["arguments"]("r4", decision=plain))
    reading.main(stage["arguments"]("r5", only, decision=plain))

    # No yardstick record, or one without its number.
    arguments = stage["arguments"]("r6", only)
    arguments[arguments.index("--yardstick") + 1] = str(tmp / "no-yardstick")
    with pytest.raises(SystemExit, match="yardstick's record was not found"):
        reading.main(arguments)
    for name in ("r1", "r2", "r3", "r4", "r6"):
        assert not (tmp / name).exists()            # nothing was written when it stopped


def test_a_pair_with_an_exam_that_has_no_output_is_counted_and_not_replaced(stage, capsys):
    tmp, manifest_path = stage["tmp"], stage["manifest"]
    _, setting_checksum, _ = stage["checksums"]
    scores = made_up_scores(manifest_path)
    del scores["SYN-W0001-E3"]                       # the implant exam of the first woman's pair
    fewer = write_made_up_run(tmp / "run-fewer", manifest_path, scores, weights="weights-0",
                              setting_name="small", setting_sha256=setting_checksum,
                              limitation="Limitation: made-up exams.")
    arguments = stage["arguments"]("lost", ("pretrained",))
    arguments[-1] = str(fewer)
    capsys.readouterr()
    reading.main(arguments)
    record = json.loads(capsys.readouterr().out)
    assert record["women"]["of them, without a pair here because an exam of the pair has no "
                           "output in one of the models (no other exam is taken)"] == 1
    assert record["women"]["on the line without the pairs on two scales, by direction"] == {FIRST: 4, SECOND: 3}

    # Five women without a pair for that reason: the stage stops and shows nothing.
    for n in range(2, 6):
        del scores[f"SYN-W000{n}-E3"]
    many = write_made_up_run(tmp / "run-many", manifest_path, scores, weights="weights-0",
                             setting_name="small", setting_sha256=setting_checksum,
                             limitation="Limitation: made-up exams.")
    arguments = stage["arguments"]("stopped", ("pretrained",))
    arguments[-1] = str(many)
    with pytest.raises(SystemExit, match="5 paired women .* nothing was shown"):
        reading.main(arguments)
    assert not (tmp / "stopped").exists()


def test_small_lines_give_their_count_and_no_estimate(stage, capsys):
    """Eight paired women, five and three: with a minimum of
    5 the cut by direction is not made; the line has its plain mean and no direction-balanced mean. A line of fewer
    than 5 women is not estimated, and its count is printed exactly."""
    from density_finetune.estimates import NOT_CUT, NOT_ENOUGH

    not_cut, not_enough = NOT_CUT.format(n=5), NOT_ENOUGH.format(n=5)
    arguments = stage["arguments"]("masked", ("pretrained",))
    arguments[arguments.index("--min-cell") + 1] = "5"
    capsys.readouterr()
    reading.main(arguments)
    record = json.loads(capsys.readouterr().out)
    lines = record["results, by model"]["pretrained"]["paired comparison, by line"]
    assert record["women"]["on the line without the pairs on two scales, by direction"] == {
        "all directions": 8, "by direction": not_cut}
    shift = lines[PRIMARY][SHIFT]
    assert shift["mean by direction"] == not_cut and shift[BALANCED] == not_cut
    # The plain mean stands: (5 x 0.5 + 3 x 0.1) / 8.
    assert shift["plain mean over all women"]["estimate"] == 0.35
    different = lines[DIFFERENT_UNITS]
    assert different["women, by direction"] == {"all directions": 4, "by direction": not_cut}
    assert "predicted category" not in different
    assert different[SHIFT]["plain mean over all women"] == not_enough


def test_the_words_of_rule_k5_as_amended_follow_the_table_of_the_analysis_plan():
    """The word comes from the implant exams alone; the word for the exams
    without an implant goes beside it and never changes it."""
    def difference(low, high):
        return {"estimate": (low + high) / 2, "interval, 95%": [low, high]}

    assert reading.implant_word(difference(0.01, 0.2)) == reading.IMPROVED
    assert reading.implant_word(difference(-0.2, -0.01)) == reading.LOWER
    assert reading.implant_word(difference(-0.05, 0.2)) == reading.NOT_DETERMINED
    assert reading.implant_word(None) == reading.NO_DIFFERENCE
    assert reading.no_implant_word(difference(-0.3, -0.01)) == reading.FELL
    assert reading.no_implant_word(difference(-0.09, 0.05)) == reading.NO_FALL
    assert reading.no_implant_word(difference(-0.2, 0.05)) == reading.NOT_DETERMINED
    # Wholly below zero is "fell" even inside the margin.
    assert reading.no_implant_word(difference(-0.08, -0.01)) == reading.FELL

    sentence = reading.report_sentence
    assert sentence(reading.IMPROVED, reading.FELL) == (
        "Improved agreement with the radiologist's call on implant exams; on exams without "
        "implants agreement fell, as expected of a model tuned for implant exams")
    assert sentence(reading.IMPROVED, reading.NO_FALL) == (
        "Improved agreement with the radiologist's call on implant exams, with no fall shown "
        "on exams without implants")
    assert sentence(reading.IMPROVED, reading.NOT_DETERMINED) == (
        "Improved agreement with the radiologist's call on implant exams; whether agreement "
        "fell on exams without implants could not be determined at this size")
    assert sentence(reading.NOT_DETERMINED, reading.FELL).startswith(
        "No change in agreement on implant exams could be shown at this size; on exams without")
    assert sentence(reading.LOWER, reading.NO_FALL).startswith(
        "Lower agreement with the radiologist's call on implant exams, with no fall shown")
    assert sentence(reading.IMPROVED, reading.NO_DIFFERENCE).startswith("not given")

    # A fall on the exams without an implant does not take "improved" away.
    agreement = {
        reading.IMPLANT_EXAMS: {"measures": {}, "minus the model it is compared with": {
            "quadratic-weighted kappa": difference(0.05, 0.25)}},
        reading.NO_IMPLANT_EXAMS[0]: {"measures": {}, "minus the model it is compared with": {
            "quadratic-weighted kappa": difference(-0.30, -0.05)}},
        reading.NO_IMPLANT_EXAMS[1]: {"women": 2, "measures": "not given: fewer than 5 women"},
    }
    words = reading.k5_words(agreement)
    found = words[reading.KAPPA_DIFFERENCE]
    assert found[reading.IMPLANT_EXAMS]["word"] == reading.IMPROVED
    assert found[reading.IMPLANT_EXAMS]["interval, 95%"] == [0.05, 0.25]
    assert found[reading.NO_IMPLANT_EXAMS[0]]["word"] == reading.FELL
    assert found[reading.NO_IMPLANT_EXAMS[0]]["interval, 95%"] == [-0.30, -0.05]
    assert found[reading.NO_IMPLANT_EXAMS[1]] == {"word": reading.NO_DIFFERENCE}
    assert words[reading.REPORT_SAYS][f"with the {reading.NO_IMPLANT_EXAMS[0]}"].endswith(
        "as expected of a model tuned for implant exams")


def test_the_stage_stops_without_check_5_or_a_headline_it_knows(stage):
    tmp = stage["tmp"]
    only = ("pretrained",)
    # A yardstick record that does not show the one-category check as passed: nothing is read.
    record_path = tmp / "yardstick" / "export" / "yardstick_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    del record["yardstick"][reading.CHECK_5]
    old = tmp / "old-yardstick" / "export"
    old.mkdir(parents=True)
    (old / "yardstick_record.json").write_text(json.dumps(record), encoding="utf-8")
    arguments = stage["arguments"]("r1", only)
    arguments[arguments.index("--yardstick") + 1] = str(tmp / "old-yardstick")
    with pytest.raises(SystemExit, match="the one-category check is passed"):
        reading.main(arguments)
    # The headline must be one of the two lines it may be.
    other = tmp / "other.toml"
    other.write_text(decision_text(*stage["checksums"]).replace(
        'line = "all women"', 'line = "the best line"'), encoding="utf-8")
    with pytest.raises(SystemExit, match="headline.line"):
        reading.main(stage["arguments"]("r2", only, decision=other))


def test_a_count_that_would_give_a_small_count_by_subtraction_is_given_in_words():
    from density_finetune.manifest import mask_part, mask_row

    # 37 of 38 beside "fewer than 5" would give the one by subtraction.
    assert mask_part(37, 38, 5) == "all but fewer than 5"
    assert mask_part(38, 38, 5) == 38 and mask_part(30, 38, 5) == 30
    assert mask_part(3, 38, 5) == "fewer than 5" and mask_part(0, 38, 5) == 0
    # A part equal to a total that is itself given in words.
    assert mask_part(37, 37, 5, total_is_given=False) == "all"
    # Cells that add up to a total given in words would give it back: the largest is hidden.
    assert mask_row({"same": 28, "different": 9, "not known": 0}, 37, 5, total_is_given=False) == {
        "same": "the rest", "different": 9, "not known": 0}
    # One cell in words and the others adding up to a known total.
    assert mask_row({"same": 37, "different": 1, "not known": 0}, 38, 5) == {
        "same": "the rest", "different": "fewer than 5", "not known": 0}
    # Two cells in words: subtraction gives only their sum.
    assert mask_row({"a": 30, "b": 2, "c": 3}, 35, 5) == {
        "a": 30, "b": "fewer than 5", "c": "fewer than 5"}
    # Nothing small: nothing hidden. And with no minimum, every count is printed.
    assert mask_row({"a": 30, "b": 8}, 38, 5) == {"a": 30, "b": 8}
    assert mask_row({"a": 37, "b": 1}, 38, 0) == {"a": 37, "b": 1}
    assert mask_part(37, 38, 0) == 37


def test_the_counts_of_women_on_the_lines_are_exact_and_cut_by_direction_by_24_2(stage, capsys):
    """Eight paired women, five and three. With a minimum of 5, every count of
    women a measure rests on is printed exactly; no line is cut by direction, as one direction
    holds fewer than 5; every estimate is to four places."""
    from density_finetune.estimates import NOT_CUT

    not_cut = NOT_CUT.format(n=5)
    arguments = stage["arguments"]("masked", ("pretrained",))
    arguments[arguments.index("--min-cell") + 1] = "5"
    capsys.readouterr()
    reading.main(arguments)
    record = json.loads(capsys.readouterr().out)
    lines = record["results, by model"]["pretrained"]["paired comparison, by line"]
    assert lines[ALL_WOMEN]["women, by direction"] == {"all directions": 8, "by direction": not_cut}
    # Same unit: 2 and 2. Different units: 3 and 1. Neither is cut.
    assert lines[SAME_UNIT]["women, by direction"] == {"all directions": 4, "by direction": not_cut}
    assert lines[DIFFERENT_UNITS]["women, by direction"] == {
        "all directions": 4, "by direction": not_cut}
    for line in lines.values():
        assert set(line["women, by direction"]) == {"all directions", "by direction"}

    head = lines[ALL_WOMEN]
    assert head[SHIFT][reading.LINE_YEARS]["women with the number"] == 8
    assert head["shift in score minus reference category"][
        "women with a reference at both exams, by direction"] == {
            "all directions": 8, "by direction": not_cut}
    # Every estimate of the paired comparison is to four places.
    def estimates(found):
        if isinstance(found, dict):
            if "estimate" in found:
                yield found["estimate"]
                yield from found.get("interval, 95%", [])
            for value in found.values():
                yield from estimates(value)
    values = [v for v in estimates(lines) if isinstance(v, float)]
    assert values and all(v == round(v, 4) for v in values)
    assert any(v != round(v, 2) for v in values)
    # Shares on every line; the table of predicted categories on the headline only.
    assert "predicted category" in head and isinstance(head[reading.SHARES], dict)
    for name, line in lines.items():
        if name != ALL_WOMEN:
            assert "predicted category" not in line
    assert isinstance(lines[PRIMARY][reading.SHARES], dict)
    # The record repeats from the yardstick's record only what it needs.
    from density_finetune.yardstick import CHECK_5, ONE_CATEGORY
    assert set(record["yardstick"][CHECK_5]) == {ONE_CATEGORY, "the rest of the check"}
    assert "women, by group" not in record["yardstick"]["the precision floor"]
    assert record["yardstick"]["the precision floor"]["value"] is not None


def rewrite_predictions(run, change):
    path = run / "stays_on_data_machine" / "predictions.csv"
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    change(rows)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_exams_scored_with_an_unclear_grey_scale_are_counted_with_the_women_they_touch(
        stage, capsys):
    """Check 7: such an exam is scored as stored and marked by the inference stage. The reading
    gives how many exams and how many paired women that is."""
    only = ("pretrained",)
    capsys.readouterr()
    reading.main(stage["arguments"]("none-unclear", only))
    block = json.loads(capsys.readouterr().out)[
        "exams with an image whose grey scale is unclear"]
    assert block["paired women with such an exam"] == 0

    def mark(rows):
        for row in rows:
            # Woman 1: her implant exam, which is in her pair. Woman 2: an exam outside her
            # pair. Woman 9 is a development woman and is not counted here.
            if row["exam_key"] in ("SYN-W0001-E3", "SYN-W0002-E1", "SYN-W0009-E1"):
                row["grey_scale_unclear"] = "1"
    rewrite_predictions(stage["runs"]["pretrained"], mark)
    reading.main(stage["arguments"]("two-unclear", only))
    block = json.loads(capsys.readouterr().out)[
        "exams with an image whose grey scale is unclear"]
    assert block["scored exams of the paired women with such an image, by implant status"] == {
        "implant": 1, "no implant": 1}
    assert block["paired women with such an exam"] == 2
    assert block["of them, women whose pair of the line of all women holds such an exam"] == 1


def test_the_reading_stops_when_an_output_belongs_to_another_woman_in_the_manifest(stage):
    def change(rows):
        for row in rows:
            if row["exam_key"] == "SYN-W0003-E1":
                row["woman_key"] = "SYN-W0004"
    rewrite_predictions(stage["runs"]["pretrained"], change)
    with pytest.raises(SystemExit, match="belong to another woman") as stopped:
        reading.main(stage["arguments"]("other-woman", ("pretrained",)))
    assert "SYN-" not in str(stopped.value)
    assert not (stage["tmp"] / "other-woman").exists()


def test_the_shares_are_each_given_apart_and_exactly():
    """Small cells are never joined: "higher", "the same", and "lower" are each
    given, with their counts, whatever few women one rests on."""
    from types import SimpleNamespace

    from density_finetune.estimates import NOT_CUT, NOT_ENOUGH

    def made_up(first, second):
        """(higher, lower, women) with no implant first, then with the implant first."""
        rows, exams = [], {}
        for direction, (higher, lower, women) in ((FIRST, first), (SECOND, second)):
            for n in range(women):
                key = f"{direction}-{n}"
                rows.append(SimpleNamespace(direction=direction, key=key))
                implant = 3 if n < higher else 1 if n < higher + lower else 2
                exams[f"implant-{key}"] = SimpleNamespace(predicted=implant)
                exams[f"other-{key}"] = SimpleNamespace(predicted=2)
        return rows, SimpleNamespace(exams=exams)

    def pair_of(row):
        return (f"implant-{row.key}", f"other-{row.key}")

    def estimates(found):
        return {cell: share["estimate"] for cell, share in found.items()}

    # Twenty women in one direction only: the line's three shares, nothing by direction.
    rows, model = made_up((2, 8, 20), (0, 0, 0))
    found = reading.category_shares(rows, pair_of, [model], 5)
    assert estimates(found["all women of the line"]) == {"higher": 0.1, "the same": 0.5,
                                                         "lower": 0.4}
    assert found[FIRST] == found[SECOND] == NOT_CUT.format(n=5)
    # Both directions hold 5 or more: each direction's three shares, a share on 1 woman too.
    rows, model = made_up((1, 6, 20), (6, 2, 10))
    found = reading.category_shares(rows, pair_of, [model], 5)
    assert estimates(found[FIRST]) == {"higher": 0.05, "the same": 0.65, "lower": 0.3}
    assert estimates(found[SECOND]) == {"higher": 0.6, "the same": 0.2, "lower": 0.2}
    # Two seeds: the mean, with the lowest and highest beside it.
    rows, one = made_up((6, 6, 20), (0, 0, 0))
    _, two = made_up((2, 6, 20), (0, 0, 0))
    found = reading.category_shares(rows, pair_of, [one, two], 5)
    assert found["all women of the line"]["higher"] == {
        "estimate": 0.2, "lowest and highest of the seeds": [0.1, 0.3]}
    # A line of fewer than 5 women: not estimated. With no minimum, every share is given.
    rows, model = made_up((2, 1, 3), (0, 0, 0))
    assert reading.category_shares(rows, pair_of, [model], 5)[
        "all women of the line"] == NOT_ENOUGH.format(n=5)
    assert set(reading.category_shares(rows, pair_of, [model], 0)[
        "all women of the line"]) == {"higher", "the same", "lower"}

    # The counts beside the shares and the table of predicted categories: exact.
    moves = ("women whose predicted category at the implant exam is higher, the same, or "
             "lower, by direction")
    table = "women, by predicted category at the no-implant exam (rows) and at the implant exam"
    rows, model = made_up((1, 6, 20), (6, 2, 10))
    cells = reading.move_cells(rows, pair_of, [model], 5)
    assert cells[reading.ALL_OF_LINE] == [("higher",), ("the same",), ("lower",)]
    found = reading.category_block(rows, pair_of, model, cells)
    assert found[moves][FIRST] == {"higher": 1, "the same": 13, "lower": 6}
    assert found[moves][SECOND] == {"higher": 6, "the same": 2, "lower": 2}
    assert found[table]["no implant: b"] == {
        "implant: a": 8, "implant: b": 15, "implant: c": 7, "implant: d": 0}
    rows, model = made_up((2, 8, 20), (0, 0, 0))
    cells = reading.move_cells(rows, pair_of, [model], 5)
    assert reading.category_block(rows, pair_of, model, cells)[moves][FIRST] == NOT_CUT.format(
        n=5)


def test_the_words_of_k5_are_read_from_the_limits_before_rounding():
    """A product prints a difference in kappa to two places. A limit of 0.004 is then
    printed as 0.0 and one of -0.096 as -0.1; the words are read from the limits as they
    were."""
    from density_finetune.estimates import EXACT_KAPPA_DIFFERENCE

    printed = {"estimate": 0.1, "interval, 95%": [0.0, 0.2]}
    other = {"estimate": -0.05, "interval, 95%": [-0.1, 0.0]}
    agreement = {
        reading.IMPLANT_EXAMS: {"measures": {}, "minus the model it is compared with": {
            "quadratic-weighted kappa": printed}},
        reading.NO_IMPLANT_EXAMS[0]: {"measures": {}, "minus the model it is compared with": {
            "quadratic-weighted kappa": other}},
        reading.NO_IMPLANT_EXAMS[1]: {"measures": {}, "minus the model it is compared with": {
            "quadratic-weighted kappa": other}},
    }
    # From the printed limits alone: not determined on both sides.
    found = reading.k5_words(agreement)[reading.KAPPA_DIFFERENCE]
    assert found[reading.IMPLANT_EXAMS]["word"] == reading.NOT_DETERMINED
    assert found[reading.NO_IMPLANT_EXAMS[0]]["word"] == reading.NOT_DETERMINED
    exact = {
        reading.IMPLANT_EXAMS: {EXACT_KAPPA_DIFFERENCE: (0.1012, 0.004, 0.2031)},
        reading.NO_IMPLANT_EXAMS[0]: {EXACT_KAPPA_DIFFERENCE: (-0.0481, -0.096, 0.0012)},
        reading.NO_IMPLANT_EXAMS[1]: {EXACT_KAPPA_DIFFERENCE: (-0.0481, -0.104, -0.0041)},
    }
    words = reading.k5_words(agreement, exact)
    found = words[reading.KAPPA_DIFFERENCE]
    assert found[reading.IMPLANT_EXAMS]["word"] == reading.IMPROVED
    assert found[reading.NO_IMPLANT_EXAMS[0]]["word"] == reading.NO_FALL
    assert found[reading.NO_IMPLANT_EXAMS[1]]["word"] == reading.FELL
    # What is printed stays as it was printed.
    assert found[reading.IMPLANT_EXAMS]["interval, 95%"] == [0.0, 0.2]
    assert "before rounding" in words["the words are read from"]


def test_the_two_model_shift_scores_the_no_implant_exam_with_the_pretrained_model(stage, capsys):
    # Seed 2 of `fc` scores every exam 0.25 higher than its made-up rule: its own shift does
    # not change, but the two-model shift (its implant exam minus the pretrained model's
    # no-implant exam) rises by 0.25.
    tmp, manifest_path = stage["tmp"], stage["manifest"]
    _, setting_checksum, _ = stage["checksums"]
    scores = {key: round(value + 0.25, 6)
              for key, value in made_up_scores(manifest_path, 0.6).items()}
    stage["runs"]["fc:2"] = write_made_up_run(
        tmp / "run-fc-2-higher", manifest_path, scores, weights="weights-2",
        setting_name="small", setting_sha256=setting_checksum,
        limitation="Limitation: made-up exams.")
    capsys.readouterr()
    reading.main(stage["arguments"]("two-model"))
    record = json.loads(capsys.readouterr().out)
    lines = record["results, by model"]["fc"]["paired comparison, by line"]

    one_model = lines[PRIMARY][SHIFT][BALANCED]
    assert one_model["estimate"] == pytest.approx(0.5)               # 0.4 and 0.6, as before
    two_model = lines[PRIMARY][reading.TWO_MODEL_SHIFT][BALANCED]
    assert two_model["lowest and highest of the seeds"] == [0.4, 0.85]
    assert two_model["estimate"] == pytest.approx(0.625, abs=0.006)    # two places
    # Against the reference it moves by the same 0.25 for seed 2, and the shift-change form comes first.
    against = lines[PRIMARY][reading.TWO_MODEL_AGAINST][BALANCED]
    own = lines[PRIMARY]["shift in score minus reference category"][BALANCED]
    assert against["estimate"] == pytest.approx(own["estimate"] + 0.125, abs=0.006)
    keys = list(lines[PRIMARY])
    assert keys.index(SHIFT) < keys.index(reading.TWO_MODEL_SHIFT)
    # On every line, and on all exams of each woman; never for the pretrained model.
    assert all(reading.TWO_MODEL_SHIFT in block for block in lines.values()
               if isinstance(block, dict) and SHIFT in block)
    every = lines[reading.ALL_EXAMS]
    assert every[reading.TWO_MODEL_SHIFT][BALANCED]["estimate"] == pytest.approx(0.625, abs=0.006)
    assert reading.TWO_MODEL_AGAINST in every
    pretrained = record["results, by model"]["pretrained"]["paired comparison, by line"]
    assert all(reading.TWO_MODEL_SHIFT not in block for block in pretrained.values()
               if isinstance(block, dict))


def test_the_reading_gives_the_block_on_its_three_groups_of_exams(stage, capsys):
    capsys.readouterr()
    reading.main(stage["arguments"]("added"))
    printed = capsys.readouterr().out
    assert "SYN-" not in printed
    record = json.loads(printed)
    assert "2026-12-11, after the first results" in record[reading.ADDED_FOR_COMPARISON]["decided"]
    for variant, result in record["results, by model"].items():
        agreement = result["agreement with the radiologist's call"]
        holds = [name for name, block in agreement.items() if reading.ADDED_FOR_COMPARISON in block]
        assert holds == [reading.IMPLANT_EXAMS, *reading.NO_IMPLANT_EXAMS]
        for name in holds:
            block, main = agreement[name][reading.ADDED_FOR_COMPARISON], agreement[name]
            assert (block["women"], block["exams"]) == (main["women"], main["exams"])
            assert (comparison.MINUS in block) == (variant != reading.PRETRAINED)
            for part in {"measures", comparison.MINUS} & set(block):
                assert block[part][comparison.QUADRATIC] == main[part]["quadratic-weighted kappa"]
