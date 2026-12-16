"""Tests of the command that reads finished training runs (the validation predictions and the counts by set), on made-up
exams only."""

import json
import shutil

import numpy as np
import pytest
from PIL import Image

from density_finetune.after_training import (
    B4_TABLE,
    COLUMN_TOTALS,
    EXAMS,
    EXAMS_BY_CATEGORY,
    LEFT_OUT,
    NOT_PREPARED,
    NOT_SCORED,
    RECORD,
    ROW_TOTAL,
    UNCLEAR_EXAMS,
    WOMEN,
    WOMEN_LEFT,
    after_training,
    category_table,
    count_by_set,
    main,
)
from density_finetune.config import sha256_of
from density_finetune.manifest import read_manifest
from density_finetune.preprocess import SMALLER_THAN_INPUT
from density_finetune.runrecord import RunStopped
from density_finetune.train import run_training
from test_train import HEIGHT, WIDTH, input_setting, made_up, training_setting

COUNTS = "counts by set (one block for each kind of exams used)"


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """Six made-up women (two in each set), one training exam with an unclear image and one
    with an image smaller than the input; one finished run of one epoch."""
    tmp = tmp_path_factory.mktemp("after-training")
    data = made_up(tmp / "data", n_women=6)
    train_exams = [e for e in read_manifest(data).all_exams if e.set == "train"]
    rng = np.random.default_rng(0)
    # No pixel at either end of the scale: the grey scale is unclear.
    Image.fromarray(rng.integers(100, 150, (HEIGHT, WIDTH), dtype=np.uint8)).save(
        train_exams[0].image_paths["L-CC"])
    Image.fromarray(rng.integers(0, 255, (HEIGHT - 100, WIDTH), dtype=np.uint8)).save(
        train_exams[1].image_paths["L-CC"])
    setting = training_setting(tmp, validation_criterion='"cross-entropy"')
    run = tmp / "runs" / "fc-seed1"
    run_training(read_manifest(data), input_setting(tmp), setting, run, seed=1, min_cell=0,
                 progress=None, manifest_sha256=sha256_of(data))
    return {"tmp": tmp, "data": data, "run": run}


def test_counts_by_set_and_the_table_of_the_chosen_epoch(finished, tmp_path):
    tmp, data, run = finished["tmp"], finished["data"], finished["run"]
    record = after_training(read_manifest(data), input_setting(tmp), [run], tmp_path / "out",
                            manifest_sha256=sha256_of(data), min_cell=0)

    counts = record[COUNTS]["implant exams"]
    training, validation = counts["training"], counts["validation"]
    # The set's own counts, and what is left out.
    assert training[WOMEN] == 2 and training[WOMEN_LEFT] == 0
    assert training[UNCLEAR_EXAMS] == 1
    assert training[NOT_PREPARED][SMALLER_THAN_INPUT] == 1
    assert training[LEFT_OUT] == sum(training[NOT_PREPARED].values())
    assert sum(training[EXAMS_BY_CATEGORY].values()) == training[EXAMS]
    assert "exams prepared" not in training and "exams the runs use" not in training
    assert validation[UNCLEAR_EXAMS] == 0
    assert SMALLER_THAN_INPUT not in validation[NOT_PREPARED]
    assert set(validation[EXAMS_BY_CATEGORY]) >= {"a", "b", "c", "d"}

    (only,) = record["runs"]
    assert only["seed"] == 1 and only["chosen epoch"] == 1
    assert only[NOT_SCORED] == validation[LEFT_OUT]
    table = only[B4_TABLE]
    # Four rows by four columns, a and b apart, and a row of column totals.
    assert list(table) == ["reference a", "reference b", "reference c", "reference d",
                           COLUMN_TOTALS]
    rows = [row for name, row in table.items() if name != COLUMN_TOTALS]
    scored = sum(row[ROW_TOTAL] for row in rows)
    assert scored == table[COLUMN_TOTALS][ROW_TOTAL] == validation[EXAMS] - validation[LEFT_OUT] == 4
    for row in table.values():
        assert set(row) == {ROW_TOTAL, "predicted a", "predicted b", "predicted c", "predicted d"}
        assert sum(n for key, n in row.items() if key != ROW_TOTAL) == row[ROW_TOTAL]
    for column in ("predicted a", "predicted b", "predicted c", "predicted d"):
        assert sum(row[column] for row in rows) == table[COLUMN_TOTALS][column]
    assert only["the two agree within 0.001"] == "agrees"

    # Nothing of a single exam, no key, and no path leaves in the record.
    text = (tmp_path / "out" / "export" / RECORD).read_text(encoding="utf-8")
    assert "SYN-W" not in text and str(tmp) not in text and "exam_key" not in text


def test_the_counts_are_the_same_with_reading_processes(finished):
    tmp, data = finished["tmp"], finished["data"]
    manifest, setting = read_manifest(data), input_setting(tmp)
    assert (count_by_set(manifest, setting, "implant exams", 0, workers=2)
            == count_by_set(manifest, setting, "implant exams", 0, workers=0))


def test_only_the_counts_of_women_are_masked(finished, tmp_path):
    # With a minimum cell of 5, the counts of exams, the reasons, and the
    # unclear exams print exactly, 1 to 4 included; the counts of women do not.
    tmp, data, run = finished["tmp"], finished["data"], finished["run"]
    record = after_training(read_manifest(data), input_setting(tmp), [run], tmp_path / "out",
                            manifest_sha256=sha256_of(data), min_cell=5,
                            describe_unclear_images=44)
    training = record[COUNTS]["implant exams"]["training"]
    assert training[WOMEN] == "fewer than 5"
    assert training[UNCLEAR_EXAMS] == 1
    assert training[NOT_PREPARED][SMALLER_THAN_INPUT] == 1
    assert isinstance(training[EXAMS], int) and isinstance(training[LEFT_OUT], int)
    assert all(isinstance(n, int) for n in training[EXAMS_BY_CATEGORY].values())
    assert training["unclear images in the describe record, all sets"] == 44
    (only,) = record["runs"]
    cells = [n for row in only[B4_TABLE].values() for n in row.values()]
    assert all(isinstance(n, int) for n in cells) and any(0 < n < 5 for n in cells)
    assert isinstance(only[NOT_SCORED], int)


def test_only_finished_runs_of_this_manifest_with_their_own_weights(finished, tmp_path):
    tmp, data, run = finished["tmp"], finished["data"], finished["run"]
    manifest, setting = read_manifest(data), input_setting(tmp)

    with pytest.raises(RunStopped, match="another manifest"):
        after_training(manifest, setting, [run], tmp_path / "a", manifest_sha256="0" * 64)
    with pytest.raises(RunStopped, match="given twice"):
        after_training(manifest, setting, [run, run], tmp_path / "b",
                       manifest_sha256=sha256_of(data))

    unfinished = tmp_path / "unfinished"
    shutil.copytree(run, unfinished)
    path = unfinished / "export" / "run_record.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["complete"] = False
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RunStopped, match="has not ended"):
        after_training(manifest, setting, [unfinished], tmp_path / "c",
                       manifest_sha256=sha256_of(data))

    swapped = tmp_path / "swapped"
    shutil.copytree(run, swapped)
    shutil.copy(swapped / "stays_on_data_machine" / "last.pt",
                swapped / "stays_on_data_machine" / "best.pt")
    with pytest.raises(RunStopped, match="not the file its record names"):
        after_training(manifest, setting, [swapped], tmp_path / "d",
                       manifest_sha256=sha256_of(data))


def test_the_command_line_writes_one_record_and_will_not_overwrite_it(finished, tmp_path, capsys):
    tmp, data, run = finished["tmp"], finished["data"], finished["run"]
    arguments = ["--manifest", str(data), "--input-setting", str(tmp / "made-up-input.toml"),
                 "--run", str(run), "--output-dir", str(tmp_path / "out"), "--device", "cpu",
                 "--min-cell", "0"]
    main(arguments)  # the describe record's count of unclear images is optional now
    assert json.loads(capsys.readouterr().out)["stage"] == "after training"
    with pytest.raises(SystemExit, match="already holds a record"):
        main(arguments)


def test_the_table_of_the_chosen_epoch_is_four_by_four_and_exact():
    # Reference a 3 and b 10; reference c: 6 predicted c and 2 predicted d; no reference d.
    reference = [0] * 3 + [1] * 10 + [2] * 8
    predicted = [0] * 3 + [1] * 10 + [2] * 6 + [3] * 2
    table = category_table(reference, predicted)
    assert table["reference a"] == {ROW_TOTAL: 3, "predicted a": 3, "predicted b": 0,
                                    "predicted c": 0, "predicted d": 0}
    assert table["reference c"] == {ROW_TOTAL: 8, "predicted a": 0, "predicted b": 0,
                                    "predicted c": 6, "predicted d": 2}
    assert table["reference d"] == {ROW_TOTAL: 0, "predicted a": 0, "predicted b": 0,
                                    "predicted c": 0, "predicted d": 0}
    assert table[COLUMN_TOTALS] == {ROW_TOTAL: 21, "predicted a": 3, "predicted b": 10,
                                    "predicted c": 6, "predicted d": 2}
