"""The stages one after another, through their command lines, on made-up exams.

The first test: counts from the manifest, a fine-tuning run, then the test women scored twice,
with the pretrained weights and with the weights the fine-tuning run chose. The second: a real
inference run, the pairs file, the yardstick, the decision record, and the
reading of the outputs.

The made-up reference categories are random, so this shows that the stages fit together and
keep their rules, not that fine-tuning helps.
"""

import csv
import json

from density_finetune import counts, infer, train
from density_finetune.synthetic import make_synthetic_dataset

HEIGHT, WIDTH = 1200, 1160


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def printed_record(capsys):
    text = capsys.readouterr().out
    assert "SYN-" not in text and ".png" not in text     # what is printed holds no key or path
    return json.loads(text[text.index("{\n"):])


def test_from_a_manifest_to_test_women_scored_before_and_after_fine_tuning(tmp_path, capsys):
    # Six made-up women. Training and validation women have an implant at every exam; the two
    # test women have an exam without an implant and then one with.
    manifest = make_synthetic_dataset(tmp_path / "data", n_women=6, height=HEIGHT, width=WIDTH,
                                      implant_patterns=("11", "11", "01"),
                                      right_views_mirrored=True)
    input_file = tmp_path / "made-up-input.toml"
    input_file.write_text(
        'name = "made-up, right views flipped"\nimage_source = "made-up images, 8-bit"\n'
        'image_mode = "L"\nflip_views = ["R-CC", "R-MLO"]\ncrop_horizontal = "left"\n'
        'value_bits = 8\n'
        'limitation = "Limitation: made-up exams; nothing here describes a real woman."\n'
        f'smaller_image = "not scorable"\nstandardize = "after crop"\nheight = {HEIGHT}\n'
        f'width = {WIDTH}\n', encoding="utf-8")
    training_file = tmp_path / "made-up-training.toml"
    training_file.write_text(
        'name = "made-up-fc"\nvariant = "fc"\nseeds = [1, 2, 3]\noptimizer = "adam"\n'
        'learning_rate = 1e-3\nbatch_size = 2\nepochs = 2\ninput_noise_sd = 0.01\n'
        'dropout = 0.2\ncrop_shift_max = 0\nloss = "cross-entropy"\n'
        'class_weighting = "none"\nexams_used = "implant exams"\n'
        'validation_criterion = "quadratic-weighted kappa"\n'
        'stop_after_epochs_without_improvement = 0\n', encoding="utf-8")

    # 1. Counts, from the manifest alone.
    counts.main(["--manifest", str(manifest), "--min-cell", "0"])
    before_scoring = printed_record(capsys)
    assert before_scoring["manifest"]["exams in the manifest"] == 12
    assert before_scoring["split"]["none of them is in training or validation"] is True
    assert before_scoring["pairing"]["paired women"] == 2
    assert before_scoring["pairing"]["paired women with a primary pair, by direction"][
        "no implant first"]["pair adjacent in exam order"] == 2

    # 2. Fine-tuning: one variant, one seed.
    train.main(["--manifest", str(manifest), "--input-setting", str(input_file),
                "--training-setting", str(training_file), "--seed", "1",
                "--output-dir", str(tmp_path / "fine-tuning"), "--device", "cpu",
                "--exams-per-forward", "2", "--min-cell", "0"])
    training = printed_record(capsys)
    assert training["complete"] is True and training["epochs run"] == 2
    assert training["counts"]["training"]["exams used"] == 4
    assert training["counts"]["validation"]["exams used"] == 4
    chosen = tmp_path / "fine-tuning" / "stays_on_data_machine" / "best.pt"

    # 3. The test women, scored with the pretrained weights and with the chosen weights.
    common = ["--manifest", str(manifest), "--input-setting", str(input_file),
              "--set", "test", "--device", "cpu", "--min-cell", "0"]
    infer.main(common + ["--output-dir", str(tmp_path / "pretrained")])
    pretrained = printed_record(capsys)
    infer.main(common + ["--output-dir", str(tmp_path / "fine-tuned"), "--weights", str(chosen)])
    fine_tuned = printed_record(capsys)

    assert pretrained["counts (exams)"]["scored"] == fine_tuned["counts (exams)"]["scored"] == 4
    assert pretrained["weights"]["kind"] == "pretrained (upstream)"
    # The inference record names the very file the training record says it chose.
    assert fine_tuned["weights"]["file sha256"] == training["chosen weights"]["file sha256"]
    assert pretrained["weights"]["file sha256"] == training["weights at the start"]["file sha256"]
    # All three runs read the same manifest under the same input setting.
    assert (pretrained["manifest"]["file sha256"] == fine_tuned["manifest"]["file sha256"]
            == training["manifest"]["file sha256"])
    assert (pretrained["input setting"]["file sha256"]
            == training["input setting"]["file sha256"])

    def scores(run):
        rows = read_rows(tmp_path / run / "stays_on_data_machine" / "predictions.csv")
        return {row["exam_key"]: [float(row[f"p_{letter}"]) for letter in "abcd"]
                for row in rows}

    before, after = scores("pretrained"), scores("fine-tuned")
    assert set(before) == set(after) == {"SYN-W0003-E1", "SYN-W0003-E2",
                                         "SYN-W0006-E1", "SYN-W0006-E2"}
    assert all(before[key] != after[key] for key in before)    # the weights did change
    for folder in ("pretrained", "fine-tuned", "fine-tuning"):
        assert [path.name for path in (tmp_path / folder / "export").iterdir()] == [
            "run_record.json"]


def test_from_real_inference_runs_to_the_reading_of_the_outputs(tmp_path, capsys, monkeypatch):
    """The pairs file, a real inference run, the yardstick, the decision record, the reading.

    Two made-up paired women (one in each direction) are the test set, and two women who never
    have an implant are the development set. The pretrained model scores all of them, so this
    shows that the reading stage and the yardstick read what the inference stage writes.
    """
    from density_finetune import pairs, reading, yardstick
    from density_finetune.config import sha256_of
    from density_finetune.runrecord import code_version

    manifest = make_synthetic_dataset(tmp_path / "data", n_women=4, height=HEIGHT, width=WIDTH,
                                      implant_patterns=("01", "10", "00", "00"))
    rows = read_rows(manifest)
    for row in rows:
        row["set"] = "test" if row["woman_key"] in ("SYN-W0001", "SYN-W0002") else "development"
    with open(manifest, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    input_file = tmp_path / "made-up-input.toml"
    input_file.write_text(
        'name = "made-up"\nimage_source = "made-up images, 8-bit"\nimage_mode = "L"\n'
        'flip_views = []\ncrop_horizontal = "left"\nvalue_bits = 8\n'
        'limitation = "Limitation: made-up exams; nothing here describes a real woman."\n'
        f'smaller_image = "not scorable"\nstandardize = "after crop"\nheight = {HEIGHT}\n'
        f'width = {WIDTH}\n', encoding="utf-8")

    infer.main(["--manifest", str(manifest), "--input-setting", str(input_file),
                "--set", "test", "--set", "development", "--device", "cpu", "--min-cell", "0",
                "--output-dir", str(tmp_path / "pretrained")])
    scored = printed_record(capsys)
    assert scored["counts (exams)"]["scored"] == 8

    pairs.main(["--manifest", str(manifest), "--input-setting", str(input_file),
                "--output-dir", str(tmp_path / "pairs"), "--min-cell", "0"])
    pairs_record = printed_record(capsys)
    assert pairs_record["pairing"]["paired women"] == 2

    # On made-up images the pretrained model may give every development exam one category.
    # Check 5 of the input setting then stops the yardstick and writes nothing, as it should.
    # To show that the rest of the chain reads what the inference stage writes, the test then
    # lifts the limit of the one-category check, which no command line can do.
    arguments = ["--manifest", str(manifest), "--run", str(tmp_path / "pretrained"),
                 "--output-dir", str(tmp_path / "yardstick"), "--min-cell", "0"]
    try:
        yardstick.main(arguments)
    except SystemExit as stopped:
        assert "Check 5 of the input setting is not passed" in str(stopped)
        assert not (tmp_path / "yardstick").exists()
        capsys.readouterr()
        monkeypatch.setattr(yardstick, "ONE_CATEGORY_SHARE", 1.01)
        yardstick.main(arguments)
    measured = printed_record(capsys)
    assert measured["yardstick"]["the precision floor"]["women, by group"] == {
        "set development": 2}
    assert measured["model"]["weights file sha256"] == scored["weights"]["file sha256"]

    decision = tmp_path / "decision.toml"
    decision.write_text(f'''
[decision]
date = "2026-12-08"
decided_by = "made-up"
[analysis_plan]
plan_commit = "made-up"
[input_setting]
name = "{scored["input setting"]["name"]}"
file_sha256 = "{scored["input setting"]["file sha256"]}"
code_commit = "{scored["code"]["commit"]}"
review_note = "made-up"
[pairs_file]
file_sha256 = "{pairs_record["pairs file"]["file sha256"]}"
women_in_the_headline = "2"
women_moved = "0"
women_without_the_pairs_on_two_scales = "0"
[headline]
line = "all women"
sentence = "A made-up sentence for the headline."
[yardstick]
precision_floor = "{measured["yardstick"]["the precision floor"]["value"]}"
groups = "{measured["yardstick"]["the precision floor"]["it is"]}"
record_sha256 = "{sha256_of(tmp_path / "yardstick" / "export" / "yardstick_record.json")}"
one_category_check = "made-up"
[reading_stage]
code_commit = "{code_version()["commit"]}"
bootstrap_seed = 3
[limitations]
sentences = ["Limitation: made-up exams; nothing here describes a real woman."]
[statement]
no_output_seen = "Nothing was seen."
''', encoding="utf-8")

    reading.main(["--manifest", str(manifest), "--pairs", str(tmp_path / "pairs"),
                  "--yardstick", str(tmp_path / "yardstick"), "--decision-record", str(decision),
                  "--model", "pretrained", str(tmp_path / "pretrained"),
                  "--output-dir", str(tmp_path / "reading"), "--draws", "100",
                  "--min-cell", "0"])
    read = printed_record(capsys)
    assert read["stage"] == "reading"
    assert read["limitation"] == "Limitation: made-up exams; nothing here describes a real woman."
    assert read["women"]["on the line without the pairs on two scales, by direction"] == {
        "no implant first": 1, "implant first": 1}
    shift = read["results, by model"]["pretrained"]["paired comparison, by line"][
        reading.ALL_WOMEN]["shift in score (implant exam minus no-implant exam)"]
    assert read["headline"]["line"] == reading.ALL_WOMEN
    # One woman in each direction: the estimate is the mean of their two differences.
    before = {row["exam_key"]: sum((k + 1) * float(row[f"p_{letter}"])
                                   for k, letter in enumerate("abcd"))
              for row in read_rows(tmp_path / "pretrained" / "stays_on_data_machine"
                                   / "predictions.csv")}
    first = before["SYN-W0001-E2"] - before["SYN-W0001-E1"]
    second = before["SYN-W0002-E1"] - before["SYN-W0002-E2"]
    assert shift["average of the two direction means"]["estimate"] == round(
        (first + second) / 2, 4)
    assert read["models"]["pretrained"]["exams with outputs"] == 8
