"""Tests of the inference stage, the input-setting files, and the run record.

Made-up exams, plus the public sample exam. The made-up images are 1200 by 1160 pixels, close to
the smallest the network accepts, to keep the tests quick; the setting files written here say so.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from density_finetune.config import ConfigError, load_input_setting
from density_finetune.infer import RunStopped, main, run_inference
from density_finetune.manifest import DUPLICATE_VIEW, MISSING_VIEW, read_manifest
from density_finetune.preprocess import (
    BRIGHT_BACKGROUND,
    FILE_NOT_FOUND,
    OTHER_IMAGE_MODE,
    SMALLER_THAN_INPUT,
    Preparation,
)
from density_finetune.synthetic import make_synthetic_dataset
from density_finetune.upstream import upstream_dir

REPOSITORY = Path(__file__).resolve().parents[1]
PUBLISHED_CNN_OUTPUT = np.array([0.209689, 0.765076, 0.024949, 0.000285853])
HEIGHT, WIDTH = 1200, 1160


def setting_file(folder, name="made-up", flip_views="[]", **changes):
    entries = {"image_source": '"made-up images, 8-bit"', "image_mode": '"L"',
               "limitation": '""', "value_bits": 8,
               "crop_horizontal": '"left"', "smaller_image": '"not scorable"',
               "standardize": '"after crop"', "height": HEIGHT, "width": WIDTH}
    entries.update(changes)
    lines = [f'name = "{name}"', f"flip_views = {flip_views}"]
    lines += [f"{key} = {value}" for key, value in entries.items() if value is not None]
    path = folder / f"{name}.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def made_up(folder, **options):
    folder.mkdir()
    return make_synthetic_dataset(folder, height=HEIGHT, width=WIDTH, **options)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def rewrite(manifest_path, change):
    rows = read_rows(manifest_path)
    rows = change(rows) or rows
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_a_run_scores_what_it_can_counts_the_rest_and_exports_no_keys(tmp_path):
    manifest_path = made_up(tmp_path / "data", n_women=3, exams_per_woman=2,
                            right_views_mirrored=True)
    # Three exams are damaged, each in a different way.
    (tmp_path / "data" / "images" / "SYN-W0001-E1_L-CC.png").unlink()
    Image.fromarray(np.full((100, 100), 9, dtype=np.uint8)).save(
        tmp_path / "data" / "images" / "SYN-W0002-E1_L-CC.png")
    rewrite(manifest_path, lambda rows: [
        row for row in rows
        if not (row["exam_key"] == "SYN-W0003-E1" and row["view"] == "R-MLO")])

    setting = load_input_setting(setting_file(tmp_path, flip_views='["R-CC", "R-MLO"]'))
    record = run_inference(read_manifest(manifest_path), setting, tmp_path / "run", min_cell=0)

    predictions = read_rows(tmp_path / "run" / "stays_on_data_machine" / "predictions.csv")
    assert {row["exam_key"] for row in predictions} == {
        "SYN-W0001-E2", "SYN-W0002-E2", "SYN-W0003-E2"}
    for row in predictions:
        probabilities = [float(row[f"p_{letter}"]) for letter in "abcd"]
        assert sum(probabilities) == pytest.approx(1.0, abs=1e-5)
        assert row["implant"] == "1" and row["exam_order"] == "2"

    not_scored = {row["exam_key"]: row["reason"]
                  for row in read_rows(tmp_path / "run" / "stays_on_data_machine" / "not_scored.csv")}
    assert not_scored == {"SYN-W0001-E1": FILE_NOT_FOUND, "SYN-W0002-E1": SMALLER_THAN_INPUT,
                          "SYN-W0003-E1": MISSING_VIEW}

    assert record["complete"] is True
    assert record["counts (exams)"] == {
        "in the manifest": 6, "with one image per view, in the sets scored": 5, "scored": 3,
        "scored, with four finite probabilities that sum to 1": 3,
        "not scored for a reason found when the images were prepared": 2,
        "scored as stored and marked, with an image whose grey scale is unclear, by implant "
        "status": {"no implant": 0, "implant": 0},
    }
    table = record["scorability"]["exams, by implant status"]
    assert table["implant"]["scorable"] == 3
    assert table["no implant"] == {"scorable": 0, MISSING_VIEW: 1, DUPLICATE_VIEW: 0,
                                   "a view missing and a view repeated": 0, "other reason": 2,
                                   "left out in the manifest": 0}
    assert record["input setting"]["name"] == "made-up"
    assert record["input setting"]["flip_views"] == ["R-CC", "R-MLO"]
    assert record["environment"]["torch"] == torch.__version__
    assert len(record["code"]["commit"]) == 40 or record["code"]["commit"].startswith("unknown")

    export = tmp_path / "run" / "export"
    assert [path.name for path in export.iterdir()] == ["run_record.json"]
    exported = (export / "run_record.json").read_text(encoding="utf-8")
    assert json.loads(exported) == record
    for forbidden in ("SYN-", ".png", str(tmp_path), tmp_path.name, "p_a"):
        assert forbidden not in exported

    with pytest.raises(FileExistsError):
        run_inference(read_manifest(manifest_path), setting, tmp_path / "run")


def test_flipping_mirrored_right_views_gives_the_output_of_the_unmirrored_exam(tmp_path):
    """The same made-up exam stored two ways must score the same once the setting flips it."""
    plain = made_up(tmp_path / "plain", n_women=1, exams_per_woman=1)
    mirrored = made_up(tmp_path / "mirrored", n_women=1, exams_per_woman=1,
                       right_views_mirrored=True)
    no_flip = load_input_setting(setting_file(tmp_path, name="no-flip"))
    flip = load_input_setting(setting_file(tmp_path, name="flip-right",
                                           flip_views='["R-CC", "R-MLO"]'))

    def scored(manifest_path, setting, run):
        run_inference(read_manifest(manifest_path), setting, tmp_path / run)
        row = read_rows(tmp_path / run / "stays_on_data_machine" / "predictions.csv")[0]
        return [row[f"p_{letter}"] for letter in "abcd"]

    reference = scored(plain, no_flip, "run-plain")
    assert scored(mirrored, flip, "run-flipped") == reference
    assert scored(mirrored, no_flip, "run-not-flipped") != reference


def test_sixteen_bit_files_score_as_their_eight_bit_twins(tmp_path):
    """The same made-up exam as 8-bit files and as 16-bit files holding 12-bit values."""
    eight = made_up(tmp_path / "eight", n_women=1, exams_per_woman=1)
    sixteen = made_up(tmp_path / "sixteen", n_women=1, exams_per_woman=1, sixteen_bit=True)
    for_8 = load_input_setting(setting_file(tmp_path, name="eight"))
    for_16 = load_input_setting(setting_file(
        tmp_path, name="sixteen", image_source='"made-up images, 16-bit"', image_mode='"I;16"'))

    def scored(manifest_path, setting, run):
        record = run_inference(read_manifest(manifest_path), setting, tmp_path / run, min_cell=0)
        rows = read_rows(tmp_path / run / "stays_on_data_machine" / "predictions.csv")
        return record, [np.array([float(row[f"p_{letter}"]) for letter in "abcd"]) for row in rows]

    record_16, from_16 = scored(sixteen, for_16, "run-16")
    record_8, from_8 = scored(eight, for_8, "run-8")
    assert np.allclose(from_16[0], from_8[0], rtol=1e-4, atol=1e-7)
    assert record_16["input setting"]["image_source"] == "made-up images, 16-bit"
    assert record_16["input setting"]["image_mode"] == "I;16"

    # The setting for one copy of the images refuses the other copy: nothing is scored.
    wrong, none = scored(sixteen, for_8, "run-wrong-copy")
    assert none == [] and wrong["counts (exams)"]["scored"] == 0
    assert wrong["scorability"]["exams with another reason, by implant status and reason"][
        "no implant"] == {OTHER_IMAGE_MODE: 1}


def sample_exam_manifest(folder):
    path = folder / "sample.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("woman_key", "exam_key", "view", "image_path", "density_reference",
                         "set", "implant"))
        for view in ("L-CC", "R-CC", "L-MLO", "R-MLO"):
            writer.writerow(("sample", "sample-exam", view, f"{view}.png", "", "", "0"))
    return path


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA device on this machine"))]


@pytest.mark.parametrize("device", DEVICES)
def test_the_sample_exam_through_the_whole_stage_gives_the_published_output(tmp_path, device, capsys):
    main(["--manifest", str(sample_exam_manifest(tmp_path)),
          "--image-root", str(upstream_dir() / "images"),
          "--input-setting", str(REPOSITORY / "configs" / "input" / "as-supplied.toml"),
          "--output-dir", str(tmp_path / "run"), "--device", device, "--min-cell", "0"])
    printed = json.loads(capsys.readouterr().out)
    assert printed["counts (exams)"]["scored"] == 1
    assert printed["input setting"]["name"] == "as-supplied"
    assert printed["environment"]["device"] == device

    row = read_rows(tmp_path / "run" / "stays_on_data_machine" / "predictions.csv")[0]
    probabilities = np.array([float(row[f"p_{letter}"]) for letter in "abcd"])
    assert np.allclose(probabilities, PUBLISHED_CNN_OUTPUT, rtol=1e-3, atol=1e-6)


def test_a_bright_background_is_not_scored_and_an_unclear_grey_scale_is_scored_and_marked(tmp_path):
    """Check 7 in the scoring stage: nothing is inverted."""
    manifest_path = made_up(tmp_path / "data", n_women=3, exams_per_woman=1)
    images = tmp_path / "data" / "images"
    # One image of the first woman is stored as its negative: its background is bright.
    path = images / "SYN-W0001-E1_R-CC.png"
    Image.fromarray(255 - np.asarray(Image.open(path))).save(path)
    # One image of the second woman is half black and half white: neither end is twice the other.
    halves = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    halves[:, WIDTH // 2:] = 255
    Image.fromarray(halves).save(images / "SYN-W0002-E1_L-MLO.png")

    record = run_inference(read_manifest(manifest_path), load_input_setting(setting_file(tmp_path)),
                           tmp_path / "run", min_cell=0)
    kept = tmp_path / "run" / "stays_on_data_machine"
    assert {row["exam_key"]: row["reason"] for row in read_rows(kept / "not_scored.csv")} == {
        "SYN-W0001-E1": BRIGHT_BACKGROUND}
    assert {row["exam_key"]: row["grey_scale_unclear"]
            for row in read_rows(kept / "predictions.csv")} == {
        "SYN-W0002-E1": "1", "SYN-W0003-E1": "0"}
    assert record["counts (exams)"]["scored"] == 2
    assert record["counts (exams)"][
        "scored as stored and marked, with an image whose grey scale is unclear, by implant "
        "status"] == {"no implant": 1, "implant": 0}
    assert record["scorability"]["exams, by implant status"]["no implant"]["other reason"] == 1


def test_only_the_named_sets_are_scored(tmp_path):
    manifest_path = made_up(tmp_path / "data", n_women=2, exams_per_woman=1)  # train, validation
    setting = load_input_setting(setting_file(tmp_path))
    record = run_inference(read_manifest(manifest_path), setting, tmp_path / "run",
                           sets=["validation"], min_cell=0)
    predictions = read_rows(tmp_path / "run" / "stays_on_data_machine" / "predictions.csv")
    assert [row["set"] for row in predictions] == ["validation"]
    assert record["counts (exams)"]["scored"] == 1
    assert record["sets scored"] == ["validation"]


def test_a_repeated_view_the_manifest_has_not_resolved_stops_the_run(tmp_path):
    manifest_path = made_up(tmp_path / "data", n_women=2, exams_per_woman=2)

    def repeat_a_view(rows):
        extra = dict(rows[0])
        extra["image_path"] = "images/one-more.png"
        rows.append(extra)

    rewrite(manifest_path, repeat_a_view)
    setting = load_input_setting(setting_file(tmp_path))
    with pytest.raises(RunStopped, match="1 exam.s. in the manifest list a view more than once") as stopped:
        run_inference(read_manifest(manifest_path), setting, tmp_path / "run")
    assert "SYN-" not in str(stopped.value)
    assert not (tmp_path / "run").exists()
    # From the command line the same stop is one line, not a Python trace.
    with pytest.raises(SystemExit, match="list a view more than once"):
        main(["--manifest", str(manifest_path), "--input-setting", str(setting_file(tmp_path)),
              "--output-dir", str(tmp_path / "run")])


def test_every_run_record_carries_the_line_of_limitation(tmp_path):
    manifest_path = made_up(tmp_path / "data", n_women=1, exams_per_woman=1)
    line = "Limitation: made-up exams; nothing here describes a real woman."
    with_line = load_input_setting(setting_file(tmp_path, name="with-line",
                                                limitation=f'"{line}"'))
    record = run_inference(read_manifest(manifest_path), with_line, tmp_path / "run")
    assert record["limitation"] == line
    assert record["input setting"]["limitation"] == line
    exported = json.loads((tmp_path / "run" / "export" / "run_record.json").read_text("utf-8"))
    assert exported["limitation"] == line

    # A setting must say so in words when it has none; the record then says that none is stated.
    none = load_input_setting(setting_file(tmp_path, name="no-line"))
    assert run_inference(read_manifest(manifest_path), none, tmp_path / "run-2")[
        "limitation"] == "none stated in the input setting"
    with pytest.raises(ConfigError, match="lacks these entries: limitation"):
        load_input_setting(setting_file(tmp_path, name="line-left-out", limitation=None))
    with pytest.raises(ConfigError, match="limitation must be a text"):
        load_input_setting(setting_file(tmp_path, name="line-not-text", limitation="3"))


def test_input_setting_files_must_be_complete_and_allowed(tmp_path):
    shipped = load_input_setting(REPOSITORY / "configs" / "input" / "as-supplied.toml")
    assert shipped.name == "as-supplied"
    assert shipped.preparation == Preparation.as_supplied()
    assert shipped.image_mode == "L" and "sample exam" in shipped.image_source
    assert shipped.limitation == ""
    assert len(shipped.file_sha256) == 64

    with pytest.raises(ConfigError, match="lacks these entries: standardize"):
        load_input_setting(setting_file(tmp_path, name="incomplete", standardize=None))
    with pytest.raises(ConfigError, match="lacks these entries: image_source"):
        load_input_setting(setting_file(tmp_path, name="no-source", image_source=None))
    with pytest.raises(ConfigError, match="must not be a path"):
        load_input_setting(setting_file(tmp_path, name="a-path", image_source='"/data/images"'))
    with pytest.raises(ConfigError, match="unknown entries: resize"):
        load_input_setting(setting_file(tmp_path, name="extra", resize="0.5"))
    with pytest.raises(ConfigError, match="crop_horizontal"):
        load_input_setting(setting_file(tmp_path, name="wrong", crop_horizontal='"middle"'))
