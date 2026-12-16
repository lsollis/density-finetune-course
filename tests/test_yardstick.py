"""Tests of the yardstick, on made-up exams with made-up outputs. No model is run."""

import csv
import json

import numpy as np
import pytest

from density_finetune.estimates import score
from density_finetune.manifest import read_manifest
from density_finetune.outputs import read_model_outputs
from density_finetune.runrecord import RunStopped
from density_finetune.synthetic import (
    make_synthetic_dataset,
    probabilities_with_score,
    write_made_up_run,
)
from density_finetune.yardstick import main as yardstick_main, read_groups, yardstick

ALL, SAME, DIFFERENT = ("all pairs", "pairs from the same model of unit",
                        "pairs from different models of unit")
CHANGE = "change in score, later exam minus earlier (one value per woman)"
FLOOR = "the precision floor"

#: The made-up scores, by woman and exam. Women 1 to 3 never have an implant (three exams
#: each), women 4 and 5 always have one, and woman 6 has an exam of each kind.
SCORES = {
    "SYN-W0001": (2.0, 2.5, 2.4),      # changes +0.5 and -0.1: mean 0.2
    "SYN-W0002": (3.0, 3.0, 3.2),      # 0.0 and +0.2: mean 0.1
    "SYN-W0003": (1.5, 1.2, None),     # -0.3; her third exam has no output
    "SYN-W0004": (2.0, 2.2, 2.2),
    "SYN-W0005": (3.0, 2.6, 2.6),
    "SYN-W0006": (2.0, 3.0),
}
SETS = {"SYN-W0001": "development", "SYN-W0002": "development", "SYN-W0003": "development",
        "SYN-W0004": "train", "SYN-W0005": "validation", "SYN-W0006": "test"}


def rewrite(manifest_path, change):
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    change(rows)
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def made_up(tmp_path):
    manifest_path = make_synthetic_dataset(
        tmp_path / "data", n_women=6, height=8, width=8,
        implant_patterns=("000", "000", "000", "111", "111", "01"),
        unit_patterns=("AAB",), years_between_exams=2.0)

    def change(rows):
        for row in rows:
            row["set"] = SETS[row["woman_key"]]
            row["group"] = {"development": "E", "test": "A"}.get(row["set"], "C")
    rewrite(manifest_path, change)
    scores = {f"{woman}-E{n}": value for woman, values in SCORES.items()
              for n, value in enumerate(values, start=1) if value is not None}
    run = write_made_up_run(tmp_path / "run", manifest_path, scores)
    return manifest_path, run


def test_made_up_probabilities_have_the_score_asked_for():
    for value in (1.0, 1.25, 2.5, 3.999, 4.0):
        p = probabilities_with_score(value)
        assert sum(p) == pytest.approx(1.0) and min(p) >= 0
        assert score(p) == pytest.approx(value)


def test_the_yardstick_gives_one_value_per_woman_by_unit(made_up):
    manifest_path, run = made_up
    outputs = read_model_outputs("pretrained", [run])
    assert len(outputs.exams) == 16 and outputs.exams["SYN-W0001-E2"].score == pytest.approx(2.5)
    result = yardstick(read_manifest(manifest_path), outputs, ["development"], min_cell=0)

    lines = result["by group, implant status, and unit"]["set development"][
        "no implant at both exams"]
    everything = lines[ALL]
    assert everything["women"] == 3 and everything["pairs of exams"] == 5
    # One value per woman: 0.2, 0.1, -0.3.
    assert everything[CHANGE]["mean"] == pytest.approx(0.0, abs=1e-4)
    assert everything[CHANGE]["median"] == pytest.approx(0.1)
    assert everything[CHANGE]["standard deviation"] == pytest.approx(np.sqrt(0.07), abs=1e-4)
    assert everything["size of the change in score"]["median"] == pytest.approx(0.2)
    # Exams are two years apart, so the change per year is half the change.
    assert everything["change in score per year (one value per woman)"][
        "median"] == pytest.approx(0.05)
    # The first two exams of a woman are from one unit and the third from another.
    assert lines[SAME]["women"] == 3 and lines[SAME]["pairs of exams"] == 3
    assert lines[SAME][CHANGE]["median"] == pytest.approx(0.0)        # 0.5, 0.0, -0.3
    assert lines[DIFFERENT]["women"] == 2 and lines[DIFFERENT]["pairs of exams"] == 2
    assert lines[DIFFERENT][CHANGE]["mean"] == pytest.approx(0.05)    # -0.1 and 0.2

    # The quantile limit is for descriptions of the women only, so model outputs give
    # every quantile (three women: the quartiles too); the statistical floor still holds.
    by_rule = yardstick(read_manifest(manifest_path), outputs, ["development"], min_cell=3)[
        "by group, implant status, and unit"]["set development"]["no implant at both exams"]
    assert by_rule[ALL][CHANGE]["median"] == pytest.approx(0.1)
    assert isinstance(by_rule[ALL][CHANGE]["lower quartile"], float)
    assert by_rule[DIFFERENT]["change in score"] == "not estimated: fewer than 3 women"
    assert by_rule[DIFFERENT]["women"] == 2

    # Asked after the first reading: the share of women whose predicted category differs
    # between her earliest two neighbouring exams: a share with its count, to four places.
    from density_finetune.yardstick import CATEGORY_DIFFERS
    differs = sum(outputs.exams[f"{woman}-E2"].predicted != outputs.exams[f"{woman}-E1"].predicted
                  for woman in ("SYN-W0001", "SYN-W0002", "SYN-W0003"))
    assert result[CATEGORY_DIFFERS] == {"set development": {
        "share": round(differs / 3, 4), "women": differs, "of women": 3}}
    floor = yardstick(read_manifest(manifest_path), outputs, ["development"], min_cell=5)
    assert floor[CATEGORY_DIFFERS] == {"set development": "not estimated: fewer than 5 women"}

    # The precision floor: each woman's earliest pair (0.5, 0.0, -0.3), one group.
    number = result[FLOOR]
    assert number["value"] == pytest.approx(np.std([0.5, 0.0, -0.3], ddof=1), abs=1e-4)
    assert number["it is"] == "the standard deviation of set development alone"
    assert number["floor for the half-width of the interval of the shift (0.2 times the value)"
                  ] == pytest.approx(0.2 * np.std([0.5, 0.0, -0.3], ddof=1), abs=1e-4)


def test_the_number_of_t7_combines_the_groups_by_their_variances(made_up, tmp_path, capsys):
    manifest_path, run = made_up
    yardstick_main(["--manifest", str(manifest_path), "--run", str(run),
                    "--set", "development", "--set", "train", "--set", "validation",
                    "--group-column", "group", "--group", "E", "--group", "C",
                    "--output-dir", str(tmp_path / "yardstick"), "--min-cell", "0"])
    printed = capsys.readouterr().out
    assert "SYN-" not in printed and str(tmp_path) not in printed
    record = json.loads(printed)
    assert record["stage"] == "yardstick" and record["model"]["name"] == "pretrained"
    assert record["model"]["weights file sha256"] == "made-up weights"
    number = record["yardstick"][FLOOR]
    # Group E: 0.5, 0.0, -0.3. Group C: +0.2 and -0.4. Variances averaged, then the root.
    expected = np.sqrt((np.var([0.5, 0.0, -0.3], ddof=1) + np.var([0.2, -0.4], ddof=1)) / 2)
    assert number["value"] == pytest.approx(expected, abs=1e-4)
    assert number["it is"] == "the square root of the mean of the variances of group C, group E"
    assert number["women, by group"] == {"group C": 2, "group E": 3}
    table = record["yardstick"]["by group, implant status, and unit"]
    assert set(table) == {"group C", "group E"}
    assert table["group C"]["implant at both exams"][ALL]["pairs of exams"] == 4
    assert (tmp_path / "yardstick" / "export" / "yardstick_record.json").is_file()

    # One group of 3 women: counted exactly, and not estimated.
    floor = yardstick(read_manifest(manifest_path), read_model_outputs("pretrained", [run]),
                      ["development"])
    assert floor[FLOOR]["value"] is None
    assert floor["by group, implant status, and unit"]["set development"][
        "no implant at both exams"][ALL]["women"] == 3

    # Two groups, one of 2 women: the cut by group is not made; it stops.
    with pytest.raises(RunStopped, match="not cut by them"):
        yardstick(read_manifest(manifest_path), read_model_outputs("pretrained", [run]),
                  ["development", "train", "validation"],
                  groups=read_groups(manifest_path, "group"), only_groups=["E", "C"])


def test_the_yardstick_never_reads_a_test_woman_or_a_woman_with_both_statuses(made_up, tmp_path):
    manifest_path, run = made_up
    manifest, outputs = read_manifest(manifest_path), read_model_outputs("pretrained", [run])
    with pytest.raises(RunStopped, match="never taken from the test set"):
        yardstick(manifest, outputs, ["development", "test"])
    with pytest.raises(SystemExit, match="never taken from the test set"):
        yardstick_main(["--manifest", str(manifest_path), "--run", str(run), "--set", "test",
                        "--output-dir", str(tmp_path / "y")])
    assert not (tmp_path / "y").exists()

    def move(rows):
        for row in rows:
            if row["woman_key"] == "SYN-W0006":
                row["set"] = "development"
    rewrite(manifest_path, move)
    with pytest.raises(RunStopped, match="1 woman .* both implant statuses"):
        yardstick(read_manifest(manifest_path), outputs, ["development"])


def test_outputs_are_read_only_from_finished_runs_that_agree(made_up, tmp_path):
    manifest_path, run = made_up
    with pytest.raises(RunStopped, match="scored in two run folders"):
        read_model_outputs("pretrained", [run, run])
    other = write_made_up_run(tmp_path / "other", manifest_path, {}, weights="other weights")
    with pytest.raises(RunStopped, match="different weights"):
        read_model_outputs("pretrained", [run, other])
    record_path = run / "export" / "run_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["complete"] = False
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RunStopped, match="finished inference run"):
        read_model_outputs("pretrained", [run])
    with pytest.raises(RunStopped, match="no readable run record"):
        read_model_outputs("pretrained", [tmp_path / "nowhere"])


def test_check_5_of_the_input_setting_is_in_the_record_and_stops_the_stage(made_up, tmp_path, capsys):
    """The one-category check, on the no-implant exams the yardstick reads."""
    from density_finetune.yardstick import CHECK_5, ONE_CATEGORY

    manifest_path, run = made_up
    yardstick_main(["--manifest", str(manifest_path), "--run", str(run),
                    "--output-dir", str(tmp_path / "yardstick"), "--min-cell", "0"])
    check = json.loads(capsys.readouterr().out)["yardstick"][CHECK_5]
    # Women 1 to 3: eight exams with an output, none with an implant.
    assert check["no-implant exams with an output"] == 8
    from density_finetune.yardstick import CATEGORY_CELLS
    assert sum(check[CATEGORY_CELLS].values()) == 8
    assert check[ONE_CATEGORY] is False
    assert check["largest share of the exams in one predicted category"] < 0.9
    agreement = check["agreement with the radiologist's call, intervals by woman"]
    assert agreement["women"] == 3 and agreement["exams"] == 8
    low, high = agreement["measures"]["quadratic-weighted kappa"]["interval, 95%"]
    assert low <= agreement["measures"]["quadratic-weighted kappa"]["estimate"] <= high

    # Every development exam in one category: the stage says so, writes nothing, and stops.
    scores = {f"{woman}-E{n}": 2.0 if SETS[woman] == "development" else value
              for woman, values in SCORES.items()
              for n, value in enumerate(values, start=1) if value is not None}
    flat = write_made_up_run(tmp_path / "flat-run", manifest_path, scores)
    with pytest.raises(SystemExit, match="Check 5 of the input setting is not passed") as stopped:
        yardstick_main(["--manifest", str(manifest_path), "--run", str(flat),
                        "--output-dir", str(tmp_path / "flat"), "--min-cell", "0"])
    assert "(its share: 1.00; exams read: 8)" in str(stopped.value)
    assert "deleted without being looked at" in str(stopped.value)
    assert not (tmp_path / "flat").exists()
    # The stop is for the pretrained model. For a model given another name the check is
    # recorded and does not stop.
    capsys.readouterr()
    yardstick_main(["--manifest", str(manifest_path), "--run", str(flat), "--model-name", "fc:1",
                    "--output-dir", str(tmp_path / "flat-variant"), "--min-cell", "0"])
    assert json.loads(capsys.readouterr().out)["yardstick"][CHECK_5][ONE_CATEGORY] is True


def test_the_yardstick_stops_when_an_output_belongs_to_another_woman_in_the_manifest(
        made_up, tmp_path):
    """Outputs are matched by exam key, and the manifest may be a later file than the one the
    run was scored from. A key that names another woman there stops the stage."""
    manifest_path, run = made_up
    predictions = run / "stays_on_data_machine" / "predictions.csv"
    with open(predictions, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["exam_key"] == "SYN-W0001-E1":
            row["woman_key"] = "SYN-W0002"
    with open(predictions, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(SystemExit, match="1 output.s. of the model pretrained belong to another "
                                         "woman") as stopped:
        yardstick_main(["--manifest", str(manifest_path), "--run", str(run),
                        "--output-dir", str(tmp_path / "yardstick"), "--min-cell", "0"])
    assert "SYN-" not in str(stopped.value)
    assert not (tmp_path / "yardstick").exists()


def test_check_5_prints_its_counts_and_its_share_exactly():
    # The exams by predicted category, never joined; the largest share
    # to four places; a cell of 1 to 4 printed as it is.
    from types import SimpleNamespace

    from density_finetune.yardstick import (CATEGORY_CELLS, LARGEST_SHARE, ONE_CATEGORY,
                                            development_check)

    def check(predicted, without_output=0, min_cell=5):
        exams = [SimpleNamespace(implant=False, exam_key=f"e{n}", woman_key=f"w{n % 30}",
                                 density_reference=None)
                 for n in range(len(predicted) + without_output)]
        outputs = SimpleNamespace(exams={f"e{n}": SimpleNamespace(predicted=c)
                                         for n, c in enumerate(predicted)})
        return development_check(exams, outputs, min_cell)

    found = check([2] * 60 + [3] * 117 + [4] * 3, without_output=2)
    assert found["no-implant exams listed"] == 182
    assert found["no-implant exams with an output"] == 180
    assert found[CATEGORY_CELLS] == {"a": 0, "b": 60, "c": 117, "d": 3}
    assert found[LARGEST_SHARE] == 0.65 and found[ONE_CATEGORY] is False
    found = check([3] * 177 + [2] * 3)
    assert found[LARGEST_SHARE] == round(177 / 180, 4) and found[ONE_CATEGORY] is True


def test_counts_of_pairs_and_women_are_exact(made_up):
    """Women 1 to 3: nine exams listed, six pairs the listing allows, one
    exam without an output."""
    manifest_path, run = made_up
    result = yardstick(read_manifest(manifest_path), read_model_outputs("pretrained", [run]),
                       ["development"], min_cell=2)
    lines = result["by group, implant status, and unit"]["set development"][
        "no implant at both exams"]
    assert lines[ALL]["pairs of exams"] == 5 and lines[ALL]["pairs the listing allows"] == 6
    assert lines[SAME]["pairs of exams"] == 3 and lines[DIFFERENT]["pairs of exams"] == 2
    assert lines[ALL]["women"] == 3 and lines[SAME]["women"] == 3
    assert lines[DIFFERENT]["women"] == 2
    assert result[FLOOR]["women, by group"] == {"set development": 3}
    assert result["women read"] == 3
    # Means and standard deviations of scores keep four places.
    assert lines[ALL][CHANGE]["standard deviation"] == round(float(np.sqrt(0.07)), 4)
