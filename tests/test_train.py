"""Tests of the training stage, on made-up exams only.

The made-up images are 1200 by 1160 pixels, close to the smallest the network accepts, and the
runs are a few exams and one or two epochs, to keep the tests quick. The made-up reference
categories are drawn at random, so nothing here says anything about how well a model learns.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from density_finetune import preprocess
from density_finetune.capacity import measure
from density_finetune.config import ConfigError, load_input_setting, load_training_setting
from density_finetune.images import VIEWS
from density_finetune.manifest import read_manifest
from density_finetune.measures import confusion_matrix, quadratic_weighted_kappa
from density_finetune.model import (
    VARIANTS,
    forward_logits,
    load_pretrained_cnn,
    select_trainable,
)
from density_finetune.runrecord import RunStopped
from density_finetune.synthetic import make_synthetic_dataset
from density_finetune.train import (
    NO_REFERENCE,
    NOT_AN_IMPLANT_EXAM,
    SPLIT_CHECK_OFF,
    class_weights,
    main,
    run_training,
)
from density_finetune.upstream import pretrained_cnn_weights

REPOSITORY = Path(__file__).resolve().parents[1]
HEIGHT, WIDTH = 1200, 1160
# Women take these in turn, as they take train, validation, test in turn: training and
# validation women have an implant at both exams, test women have one exam of each status.
TRAINABLE_SPLIT = ("11", "11", "01")


def input_setting(folder):
    path = folder / "made-up-input.toml"
    path.write_text(
        'name = "made-up"\nimage_source = "made-up images, 8-bit"\nimage_mode = "L"\nvalue_bits = 8\n'
        'limitation = "Limitation: made-up exams; nothing here describes a real woman."\n'
        'flip_views = []\ncrop_horizontal = "left"\nsmaller_image = "not scorable"\n'
        f'standardize = "after crop"\nheight = {HEIGHT}\nwidth = {WIDTH}\n', encoding="utf-8")
    return load_input_setting(path)


def training_setting(folder, name="made-up-training", **changes):
    entries = {
        "variant": '"fc"', "seeds": "[1, 2, 3]", "optimizer": '"adam"', "learning_rate": 1e-4,
        "batch_size": 2, "epochs": 1, "input_noise_sd": 0.01, "dropout": 0.2,
        "crop_shift_max": 0, "loss": '"cross-entropy"', "class_weighting": '"none"',
        "exams_used": '"implant exams"', "validation_criterion": '"quadratic-weighted kappa"',
        "stop_after_epochs_without_improvement": 0,
    }
    entries.update(changes)
    lines = [f'name = "{name}"'] + [f"{k} = {v}" for k, v in entries.items() if v is not None]
    path = folder / f"{name}.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_training_setting(path)


def made_up(folder, n_women=3, **options):
    folder.mkdir()
    options.setdefault("implant_patterns", TRAINABLE_SPLIT)
    return make_synthetic_dataset(folder, n_women=n_women, height=HEIGHT, width=WIDTH, **options)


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


def weights_of(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def changed_tensors(path):
    before = weights_of(pretrained_cnn_weights())
    after = weights_of(path)
    assert before.keys() == after.keys()
    return {name for name in before if not torch.equal(before[name], after[name])}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Three made-up women: one training, one validation, one test; two exams each."""
    folder = tmp_path_factory.mktemp("made-up")
    return made_up(folder / "data")


# ---------------------------------------------------------------------------- model pieces

def test_the_values_before_the_softmax_are_those_of_the_untouched_model():
    model = load_pretrained_cnn("cpu")
    generator = torch.Generator().manual_seed(0)
    tensors = {view: torch.randn(2, 1, HEIGHT, WIDTH, generator=generator) for view in VIEWS}
    with torch.no_grad():
        probabilities = model(tensors)
        logits = forward_logits(model, tensors)
    assert logits.shape == (2, 4)
    assert torch.allclose(torch.softmax(logits, dim=1), probabilities, atol=1e-7)
    assert not model.fc2._forward_hooks        # nothing is left attached to the model


def test_each_variant_trains_the_layers_it_names():
    model = load_pretrained_cnn("cpu")
    fc = select_trainable(model, "fc")
    assert fc == ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
    conv5 = select_trainable(model, "conv5-and-fc")
    # Each convolution layer has one filter bank for CC views and one for MLO views.
    assert len(conv5) == 3 * 4 + 4 and set(fc) < set(conv5)
    assert {name.split(".")[1] for name in conv5 if name.startswith("_conv")} == {"10", "11", "12"}
    everything = select_trainable(model, "all")
    assert everything == [name for name, _ in model.named_parameters()]
    assert len(everything) == 56
    # Going back to a narrower variant fixes the other layers again.
    select_trainable(model, "fc")
    assert [n for n, p in model.named_parameters() if p.requires_grad] == fc
    with pytest.raises(ValueError):
        select_trainable(model, "head")
    assert set(VARIANTS) == {"fc", "conv5-and-fc", "all"}


def test_quadratic_weighted_kappa():
    assert quadratic_weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == pytest.approx(1.0)
    assert quadratic_weighted_kappa([0, 0, 3, 3], [3, 3, 0, 0]) == pytest.approx(-1.0)
    # By hand, in units of 1/36 (weights are d squared over 9, counts are over 4 exams).
    # Observed: one exam is off by one category, so 1. By chance: each reference category
    # meets the predicted categories 0, 2, 2, 3 equally, so the squared distances add up to
    # 14 + 6 + 6 + 14 = 40, and a quarter of that is 10. Kappa = 1 - 1/10.
    assert quadratic_weighted_kappa([0, 1, 2, 3], [0, 2, 2, 3]) == pytest.approx(0.9)
    # Reference and prediction unrelated: exactly chance.
    assert quadratic_weighted_kappa([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.0)
    # Not defined: no exams, or one category throughout.
    assert quadratic_weighted_kappa([], []) is None
    assert quadratic_weighted_kappa([2, 2, 2], [2, 2, 2]) is None
    assert confusion_matrix([0, 1, 1], [0, 1, 3]).tolist() == [
        [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]]


def test_inverse_frequency_weights_average_to_one_over_the_exams():
    labels = [1] * 6 + [2] * 3 + [3]
    weights = class_weights(labels, "inverse frequency")
    assert weights.tolist() == pytest.approx([0.0, 10 / 18, 10 / 9, 10 / 3])
    assert float(weights[labels].mean()) == pytest.approx(1.0)
    assert class_weights(labels, "none") is None


def test_the_crop_shift_stays_inside_the_image():
    preparation = preprocess.Preparation(flip_views=(), crop_horizontal="left",
                                         smaller_image="pad", standardize="after crop",
                                         height=100, width=80)
    rng = np.random.default_rng(0)
    # Room of 30 rows (15 above, 15 below) and 200 columns to the right of the crop.
    shifts = [preprocess.draw_shift(rng, (130, 280), preparation, 100) for _ in range(400)]
    rows, columns = zip(*shifts)
    assert min(rows) == -15 and max(rows) == 15
    assert min(columns) == 0 and max(columns) == 100
    # No room, or no shift asked for: nothing moves.
    assert preprocess.draw_shift(rng, (100, 80), preparation, 100) == (0, 0)
    assert preprocess.draw_shift(rng, (90, 70), preparation, 100) == (0, 0)
    assert preprocess.draw_shift(rng, (130, 280), preparation, 0) == (0, 0)

    pixels = np.arange(130 * 280, dtype=np.float32).reshape(130, 280)
    plain = preprocess.Preparation(flip_views=(), crop_horizontal="left", smaller_image="pad",
                                   standardize="before crop", height=100, width=80)
    whole = (pixels - pixels.mean()) / pixels.std()
    assert np.allclose(preprocess.prepare_view(pixels, "L-CC", plain), whole[15:115, 0:80])
    assert np.allclose(preprocess.prepare_view(pixels, "L-CC", plain, shift=(-15, 100)),
                       whole[0:100, 100:180])
    # A shift larger than the room is held at the edge of the image.
    assert np.allclose(preprocess.prepare_view(pixels, "L-CC", plain, shift=(99, 999)),
                       whole[30:130, 200:280])


def test_training_setting_files_must_be_complete_and_allowed(tmp_path):
    for variant in VARIANTS:
        shipped = load_training_setting(REPOSITORY / "configs" / "training" / f"{variant}.toml")
        assert shipped.variant == variant and shipped.seeds == (1, 2, 3)
        assert (shipped.optimizer, shipped.learning_rate, shipped.batch_size) == ("adam", 1e-5, 4)
        assert (shipped.input_noise_sd, shipped.dropout, shipped.crop_shift_max) == (0.01, 0.2, 100)
        assert len(shipped.file_sha256) == 64

    # The settings for the comparison of learning rates: each differs from
    # its variant's published file in its name and learning rate only.
    for variant in VARIANTS:
        published = load_training_setting(REPOSITORY / "configs" / "training" / f"{variant}.toml")
        for rate in (1e-6, 1e-7):
            tag = f"{rate:.0e}".replace("e-0", "e-")
            other = load_training_setting(
                REPOSITORY / "configs" / "training" / f"{variant}-lr{tag}.toml")
            assert (other.name, other.learning_rate) == (f"{variant}-lr{tag}", rate)
            assert other.file_sha256 != published.file_sha256
            same = ("name", "learning_rate", "file_sha256")
            assert ({k: v for k, v in vars(other).items() if k not in same}
                    == {k: v for k, v in vars(published).items() if k not in same})

    with pytest.raises(ConfigError, match="lacks these entries: loss"):
        training_setting(tmp_path, name="no-loss", loss=None)
    with pytest.raises(ConfigError, match="unknown entries: weight_decay"):
        training_setting(tmp_path, name="extra", weight_decay=0.1)
    with pytest.raises(ConfigError, match="variant"):
        training_setting(tmp_path, name="wrong-variant", variant='"head"')
    with pytest.raises(ConfigError, match="seeds"):
        training_setting(tmp_path, name="no-seeds", seeds="[]")
    with pytest.raises(ConfigError, match="class_weighting"):
        training_setting(tmp_path, name="wrong-weighting", class_weighting='"balanced"')
    with pytest.raises(ConfigError, match="dropout"):
        training_setting(tmp_path, name="wrong-dropout", dropout=1.0)


# ---------------------------------------------------------------------------- the stage

def test_a_run_trains_the_named_layers_and_exports_no_keys(data, tmp_path, monkeypatch):
    opened = []
    real_reader = preprocess.read_image_and_mode
    monkeypatch.setattr(preprocess, "read_image_and_mode",
                        lambda path: (opened.append(Path(path).name), real_reader(path))[1])

    record = run_training(read_manifest(data), input_setting(tmp_path),
                          training_setting(tmp_path), tmp_path / "run", seed=2, min_cell=0,
                          progress=None)

    # Only the training woman (1) and the validation woman (2) had images opened.
    assert opened and {name[:9] for name in opened} == {"SYN-W0001", "SYN-W0002"}

    server_only = tmp_path / "run" / "stays_on_data_machine"
    assert sorted(path.name for path in server_only.iterdir()) == [
        "best.pt", "last.pt", "not_used.csv"]
    assert changed_tensors(server_only / "best.pt") == {
        "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
    # The chosen weights load into the model as the inference stage loads them.
    load_pretrained_cnn("cpu", server_only / "best.pt")

    assert record["complete"] is True
    assert (record["variant"], record["seed"]) == ("fc", 2)
    assert record["limitation"].startswith("Limitation: made-up exams")
    assert record["validation criterion"] == "quadratic-weighted kappa"
    assert record["training setting"]["seeds"] == [1, 2, 3]
    assert record["trained"] == {"tensors": 4, "values": 1053700, "of all values": 5813252}
    assert record["split check"].startswith("run and passed")
    assert record["counts"]["training"]["exams used"] == 2
    assert record["counts"]["validation"]["exams used"] == 2
    assert record["counts"]["training"]["women with an exam used"] == 1
    assert [entry["epoch"] for entry in record["epochs"]] == [0, 1]
    assert record["epochs"][1]["optimizer steps"] == 1
    assert record["epochs"][1]["training loss (mean per exam, with noise and dropout on)"] > 0
    assert (record["epochs run"], record["chosen epoch"]) == (1, 1)
    assert len(record["chosen weights"]["file sha256"]) == 64

    export = tmp_path / "run" / "export"
    assert [path.name for path in export.iterdir()] == ["run_record.json"]
    exported = (export / "run_record.json").read_text(encoding="utf-8")
    assert json.loads(exported) == record
    for forbidden in ("SYN-", ".png", str(tmp_path), tmp_path.name):
        assert forbidden not in exported

    with pytest.raises(FileExistsError):
        run_training(read_manifest(data), input_setting(tmp_path), training_setting(tmp_path),
                     tmp_path / "run", seed=2, progress=None)


def test_performance_on_few_exams_is_exact_and_only_the_women_are_masked(data, tmp_path):
    # With a minimum cell of 5 and fewer than 5 exams, the measures and the
    # counts of exams print exactly; the count of women does not.
    record = run_training(read_manifest(data), input_setting(tmp_path),
                          training_setting(tmp_path), tmp_path / "run", seed=1, min_cell=5,
                          progress=None)
    training = record["counts"]["training"]
    assert isinstance(training["exams used"], int) and 0 < training["exams used"] < 5
    assert all(isinstance(n, int) for n in training["exams used, by reference category"].values())
    assert training["women with an exam used"] == "fewer than 5"
    for entry in record["epochs"]:
        assert isinstance(entry["validation cross-entropy"], float)
    assert isinstance(record["epochs"][1][
        "training loss (mean per exam, with noise and dropout on)"], float)


def test_the_wider_variants_change_the_layers_they_name(data, tmp_path):
    conv5 = {f"_conv_layer_ls.{n}.{kind}.{part}" for n in (10, 11, 12) for kind in ("cc", "mlo")
             for part in ("weight", "bias")}
    fc = {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
    run_training(read_manifest(data), input_setting(tmp_path),
                 training_setting(tmp_path, name="conv5", variant='"conv5-and-fc"'),
                 tmp_path / "conv5", seed=1, progress=None)
    assert changed_tensors(tmp_path / "conv5" / "stays_on_data_machine" / "best.pt") == conv5 | fc

    record = run_training(read_manifest(data), input_setting(tmp_path),
                          training_setting(tmp_path, name="all", variant='"all"'),
                          tmp_path / "all", seed=1, progress=None)
    assert len(changed_tensors(tmp_path / "all" / "stays_on_data_machine" / "best.pt")) == 56
    assert record["trained"]["values"] == record["trained"]["of all values"]


def test_a_woman_with_both_implant_statuses_in_training_stops_the_run(tmp_path):
    # Every made-up woman here has one exam of each status, the training woman included.
    manifest_path = made_up(tmp_path / "data", implant_patterns=("01",))
    manifest = read_manifest(manifest_path)
    with pytest.raises(RunStopped, match="both implant statuses") as stopped:
        run_training(manifest, input_setting(tmp_path), training_setting(tmp_path),
                     tmp_path / "run", seed=1, progress=None)
    assert "SYN-" not in str(stopped.value)
    assert not (tmp_path / "run").exists()

    # Turned off by name, the run goes ahead and its record says so.
    record = run_training(manifest, input_setting(tmp_path), training_setting(tmp_path),
                          tmp_path / "run", seed=1, split_check=False, min_cell=0, progress=None)
    assert record["split check"] == SPLIT_CHECK_OFF
    # Implant exams only: one of the two exams of the training woman is used.
    assert record["counts"]["training"]["exams used"] == 1
    assert record["counts"]["training"]["exams not used, by reason"] == {NOT_AN_IMPLANT_EXAM: 1}


def test_runs_that_cannot_be_right_are_stopped(data, tmp_path):
    manifest = read_manifest(data)
    with pytest.raises(RunStopped, match="not one of the seeds"):
        run_training(manifest, input_setting(tmp_path), training_setting(tmp_path),
                     tmp_path / "run", seed=7, progress=None)
    with pytest.raises(RunStopped, match="nothing to resume"):
        run_training(manifest, input_setting(tmp_path), training_setting(tmp_path),
                     tmp_path / "run", seed=1, resume=True, progress=None)
    assert not (tmp_path / "run").exists()

    # A view listed twice, which the manifest has not resolved.
    repeated = made_up(tmp_path / "repeated")

    def repeat_a_view(rows):
        rows.append(dict(rows[0], image_path="images/one-more.png"))

    rewrite(repeated, repeat_a_view)
    with pytest.raises(RunStopped, match="list a view more than once"):
        run_training(read_manifest(repeated), input_setting(tmp_path),
                     training_setting(tmp_path), tmp_path / "run", seed=1, progress=None)
    assert not (tmp_path / "run").exists()

    # No validation woman: nothing to choose a checkpoint on.
    alone = made_up(tmp_path / "alone", n_women=1)
    with pytest.raises(RunStopped, match="0 validation exams"):
        run_training(read_manifest(alone), input_setting(tmp_path), training_setting(tmp_path),
                     tmp_path / "run", seed=1, progress=None)


def test_exams_that_cannot_be_used_are_counted_with_their_reason(tmp_path):
    manifest_path = made_up(tmp_path / "data", n_women=6)   # two women in each set

    def damage(rows):
        for row in rows:
            if row["exam_key"] == "SYN-W0001-E1":
                row["density_reference"] = ""
        return [row for row in rows
                if not (row["exam_key"] == "SYN-W0004-E1" and row["view"] == "R-MLO")]

    rewrite(manifest_path, damage)
    (tmp_path / "data" / "images" / "SYN-W0002-E2_L-CC.png").unlink()   # a validation exam

    record = run_training(read_manifest(manifest_path), input_setting(tmp_path),
                          training_setting(tmp_path), tmp_path / "run", seed=1, min_cell=0,
                          progress=None)
    training, validation = record["counts"]["training"], record["counts"]["validation"]
    assert (training["exams in the set"], training["exams used"]) == (4, 2)
    assert training["exams not used, by reason"] == {NO_REFERENCE: 1, "a view missing only": 1}
    assert (validation["exams in the set"], validation["exams used"]) == (4, 3)
    assert validation["exams not used, by reason"] == {preprocess.FILE_NOT_FOUND: 1}
    not_used = {row["exam_key"]: (row["set"], row["reason"]) for row in read_rows(
        tmp_path / "run" / "stays_on_data_machine" / "not_used.csv")}
    assert not_used == {
        "SYN-W0001-E1": ("train", NO_REFERENCE),
        "SYN-W0004-E1": ("train", "a view missing only"),
        "SYN-W0002-E2": ("validation", preprocess.FILE_NOT_FOUND),
    }


def test_adding_up_gradients_gives_what_one_larger_forward_pass_gives(tmp_path):
    """With no noise and no dropout, one exam at a time must train as two at a time do."""
    manifest = read_manifest(made_up(tmp_path / "data", n_women=6))   # 4 training exams
    setting = training_setting(tmp_path, input_noise_sd=0.0, dropout=0.0, epochs=2,
                               class_weighting='"inverse frequency"')
    for name, per_forward in (("one", 1), ("two", 2)):
        record = run_training(manifest, input_setting(tmp_path), setting, tmp_path / name,
                              seed=1, exams_per_forward=per_forward, min_cell=0, progress=None)
        assert record["exams per forward pass"] == per_forward
        assert record["epochs"][1]["optimizer steps"] == 2
    one = weights_of(tmp_path / "one" / "stays_on_data_machine" / "last.pt")["model"]
    two = weights_of(tmp_path / "two" / "stays_on_data_machine" / "last.pt")["model"]
    pretrained = weights_of(pretrained_cnn_weights())
    for name in ("fc1.weight", "fc2.weight", "fc2.bias"):
        assert not torch.equal(one[name], pretrained[name])
        assert torch.allclose(one[name], two[name], rtol=1e-4, atol=1e-7)


def test_a_resumed_run_ends_where_an_uninterrupted_run_ends(data, tmp_path):
    manifest = read_manifest(data)
    options = dict(crop_shift_max=20, learning_rate=1e-3)
    two_epochs = training_setting(tmp_path, name="two-epochs", epochs=2, **options)
    run_training(manifest, input_setting(tmp_path), two_epochs, tmp_path / "straight", seed=3,
                 min_cell=0, progress=None)

    # The same run, cut after its first epoch: only `epochs` differs while it runs, so the
    # setting file is rewritten in place and keeps its name.
    (tmp_path / "cut").mkdir()
    one_epoch = training_setting(tmp_path / "cut", name="two-epochs", epochs=1, **options)
    first = run_training(manifest, input_setting(tmp_path), one_epoch, tmp_path / "resumed",
                         seed=3, min_cell=0, progress=None)
    assert first["epochs run"] == 1
    # A setting that differs is not resumed ...
    with pytest.raises(RunStopped, match="not resumed"):
        run_training(manifest, input_setting(tmp_path), two_epochs, tmp_path / "resumed",
                     seed=3, resume=True, progress=None)
    # ... so the cut run is resumed under the full setting by giving it that fingerprint.
    last = tmp_path / "resumed" / "stays_on_data_machine" / "last.pt"
    state = weights_of(last)
    state["fingerprint"]["training setting"] = two_epochs.file_sha256
    torch.save(state, last)
    resumed = run_training(manifest, input_setting(tmp_path), two_epochs, tmp_path / "resumed",
                           seed=3, resume=True, min_cell=0, progress=None)

    assert resumed["times resumed"] == 1 and resumed["epochs run"] == 2
    straight = weights_of(tmp_path / "straight" / "stays_on_data_machine" / "last.pt")
    again = weights_of(last)
    for name in straight["model"]:
        assert torch.equal(straight["model"][name], again["model"][name]), name
    drop = ("minutes",)
    assert [{k: v for k, v in e.items() if k not in drop} for e in straight["history"]] == [
        {k: v for k, v in e.items() if k not in drop} for e in again["history"]]


def test_training_lowers_the_loss_on_the_exams_it_trains_on(tmp_path):
    """Not a claim about learning density: only that the optimizer moves the trained layers
    the right way. Six made-up training exams, no noise, no dropout, a large learning rate."""
    manifest = read_manifest(made_up(tmp_path / "data", n_women=9))
    setting = training_setting(tmp_path, input_noise_sd=0.0, dropout=0.0, learning_rate=1e-3,
                               epochs=4, validation_criterion='"cross-entropy"')
    record = run_training(manifest, input_setting(tmp_path), setting, tmp_path / "run", seed=1,
                          exams_per_forward=2, min_cell=0, progress=None)
    losses = [entry["training loss (mean per exam, with noise and dropout on)"]
              for entry in record["epochs"][1:]]
    assert losses[-1] < losses[0]
    assert record["validation criterion"] == "cross-entropy"
    values = [entry["validation cross-entropy"] for entry in record["epochs"][1:]]
    assert record["chosen epoch"] == 1 + values.index(min(values))


def test_stopping_after_epochs_without_improvement(data, tmp_path):
    # A learning rate too small to change any predicted category: the criterion is the same at
    # every epoch, so the first epoch stays chosen and the run stops after its third.
    setting = training_setting(tmp_path, epochs=6, learning_rate=1e-12, input_noise_sd=0.0,
                               stop_after_epochs_without_improvement=2)
    record = run_training(read_manifest(data), input_setting(tmp_path), setting,
                          tmp_path / "run", seed=1, min_cell=0, progress=None)
    kappas = [entry["validation quadratic-weighted kappa"] for entry in record["epochs"]]
    assert len(set(kappas)) == 1
    assert (record["epochs run"], record["stopped early"], record["chosen epoch"]) == (3, True, 1)

    # With no stopping rule every epoch is run.
    setting = training_setting(tmp_path, name="no-stop", epochs=2, learning_rate=1e-12)
    record = run_training(read_manifest(data), input_setting(tmp_path), setting,
                          tmp_path / "all-epochs", seed=1, min_cell=0, progress=None)
    assert (record["epochs run"], record["stopped early"]) == (2, False)


def test_the_command_line_runs_a_training_and_prints_the_record(data, tmp_path, capsys):
    setting = training_setting(tmp_path)
    input_setting(tmp_path)
    main(["--manifest", str(data), "--input-setting", str(tmp_path / "made-up-input.toml"),
          "--training-setting", str(tmp_path / "made-up-training.toml"), "--seed", "1",
          "--output-dir", str(tmp_path / "run"), "--device", "cpu", "--min-cell", "0"])
    printed = capsys.readouterr().out
    record = json.loads(printed[printed.index("{\n"):])
    assert record["complete"] is True and record["training setting"]["name"] == setting.name
    assert len(record["manifest"]["file sha256"]) == 64
    assert "SYN-" not in printed and ".png" not in printed

    with pytest.raises(SystemExit, match="not one of the seeds"):
        main(["--manifest", str(data), "--input-setting", str(tmp_path / "made-up-input.toml"),
              "--training-setting", str(tmp_path / "made-up-training.toml"), "--seed", "9",
              "--output-dir", str(tmp_path / "other"), "--device", "cpu"])


def test_the_capacity_tool_times_a_training_step():
    report = measure("cpu", HEIGHT, WIDTH, exams_per_forward=(1,), steps=1, variants=("fc",))
    assert report["results"] == [{"variant": "fc", "exams per forward pass": 1,
                                  "seconds per exam": report["results"][0]["seconds per exam"]}]
    assert report["results"][0]["seconds per exam"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device on this machine")
def test_a_run_on_the_gpu(data, tmp_path):
    record = run_training(read_manifest(data), input_setting(tmp_path),
                          training_setting(tmp_path, crop_shift_max=20), tmp_path / "run",
                          seed=1, device="cuda", exams_per_forward=2, min_cell=0, progress=None)
    assert record["complete"] is True and record["environment"]["device"] == "cuda"
    assert changed_tensors(tmp_path / "run" / "stays_on_data_machine" / "best.pt") == {
        "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
    report = measure("cuda", HEIGHT, WIDTH, exams_per_forward=(1,), steps=1, variants=("all",))
    assert report["results"][0]["largest GPU memory in use (GB)"] > 0


def test_the_validation_kappa_leaves_the_server_to_four_places():
    """Every measure to four places (20.10's two are withdrawn); the
    cross-entropy and the training loss keep their places."""
    from density_finetune.train import _for_export

    history = [{"epoch": 1, "training loss": 1.111111, "validation cross-entropy": 1.234567,
                "validation quadratic-weighted kappa": 0.512345},
               {"epoch": 2, "training loss": 1.0, "validation cross-entropy": 1.2,
                "validation quadratic-weighted kappa": None}]
    exported = _for_export(history)
    assert exported[0] == {"epoch": 1, "training loss": 1.111111,
                           "validation cross-entropy": 1.234567,
                           "validation quadratic-weighted kappa": 0.5123}
    assert exported[1]["validation quadratic-weighted kappa"] is None
    # What was computed is not changed: the epoch is chosen on it.
    assert history[0]["validation quadratic-weighted kappa"] == 0.512345
