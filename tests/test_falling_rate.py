"""Tests of the falling learning rate, on made-up exams only."""


import pytest
import torch

import density_finetune.train as train
from density_finetune.config import ConfigError, load_training_setting
from density_finetune.manifest import read_manifest
from density_finetune.train import RATE, run_training
from test_train import REPOSITORY, input_setting, made_up, training_setting, weights_of

TRAINING = REPOSITORY / "configs" / "training"
SCHEDULE = ("lr_schedule", "lr_factor", "lr_patience", "lr_min")
PLATEAU = dict(lr_schedule='"reduce-on-plateau"', lr_factor=0.5, lr_patience=3, lr_min=3e-5)
#: The nine settings of the first round of training, which have no learning-rate schedule.
ROUND1 = ("fc.toml", "fc-lr1e-6.toml", "fc-lr1e-7.toml", "conv5-and-fc.toml",
          "conv5-and-fc-lr1e-6.toml", "conv5-and-fc-lr1e-7.toml", "all.toml", "all-lr1e-6.toml",
          "all-lr1e-7.toml")


# ---------------------------------------------------------------------------- the settings

def test_the_nine_round_1_settings_have_no_schedule():
    for name in ROUND1:
        assert load_training_setting(TRAINING / name).lr_schedule == "none", name


def test_the_two_plateau_settings_differ_from_their_published_files_only_as_written():
    for variant in ("all", "conv5-and-fc"):
        published = load_training_setting(TRAINING / f"{variant}.toml")
        plateau = load_training_setting(TRAINING / f"{variant}-plateau.toml")
        assert plateau.name == f"{variant}-plateau" and plateau.seeds == (1, 2, 3)
        assert (plateau.lr_schedule, plateau.lr_factor, plateau.lr_patience, plateau.lr_min) == (
            "reduce-on-plateau", 0.5, 3, 1e-7)
        assert plateau.epochs == 200                 # the cap of the second round
        same = ("name", "epochs", "file_sha256", *SCHEDULE)
        assert ({k: v for k, v in vars(plateau).items() if k not in same}
                == {k: v for k, v in vars(published).items() if k not in same})

    # Runs 5 and 6: `all` at the fixed rate, seeds 2 and 3, the cap at 200, no schedule.
    published = load_training_setting(TRAINING / "all.toml")
    fixed = load_training_setting(TRAINING / "all-fixed-cap200.toml")
    assert (fixed.name, fixed.seeds, fixed.epochs, fixed.lr_schedule) == (
        "all-fixed-cap200", (2, 3), 200, "none")
    same = ("name", "seeds", "epochs", "file_sha256")
    assert ({k: v for k, v in vars(fixed).items() if k not in same}
            == {k: v for k, v in vars(published).items() if k not in same})


def test_the_entries_of_the_schedule_are_checked(tmp_path):
    with pytest.raises(ConfigError, match="lacks: lr_min"):
        training_setting(tmp_path, name="a", **{**PLATEAU, "lr_min": None})
    with pytest.raises(ConfigError, match="but no lr_schedule"):
        training_setting(tmp_path, name="b", lr_factor=0.5)
    with pytest.raises(ConfigError, match="lr_factor"):
        training_setting(tmp_path, name="c", **{**PLATEAU, "lr_factor": 1.0})
    with pytest.raises(ConfigError, match="lr_min"):
        training_setting(tmp_path, name="d", **{**PLATEAU, "lr_min": 1e-3})
    with pytest.raises(ConfigError, match="lr_patience"):
        training_setting(tmp_path, name="e", **{**PLATEAU, "lr_patience": -1})
    with pytest.raises(ConfigError, match="lr_schedule"):
        training_setting(tmp_path, name="f", **{**PLATEAU, "lr_schedule": '"cosine"'})


# ---------------------------------------------------------------------------- the schedule

#: Validation cross-entropy by epoch (epoch 0 is before training). Epoch 1 sets the lowest;
#: epochs 2 to 5 are four in a row without improvement, so the rate is halved after epoch 5;
#: the count starts again, and epochs 6 to 9 give the second cut, to the floor; epoch 10
#: improves; epochs 11 to 14 are four more without improvement, but the rate is at its floor.
SCRIPT = [9.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]


@pytest.fixture
def scripted(monkeypatch):
    """Training and validation replaced by a script: no image is read and no weight moves,
    and each epoch's validation cross-entropy is the script's value for that epoch."""
    now = {"epoch": 0}

    def one_epoch(model, optimizer, *args, epoch, **kwargs):
        now["epoch"] = epoch
        return 0.0, 1, 1, {}

    def evaluate(model, exams, *args, **kwargs):
        return torch.zeros((len(exams), 4)), torch.zeros(len(exams), dtype=torch.long), {}

    def criterion_value(logits, labels, name):
        return SCRIPT[now["epoch"]] if name == "cross-entropy" else 0.0

    monkeypatch.setattr(train, "_train_one_epoch", one_epoch)
    monkeypatch.setattr(train, "evaluate", evaluate)
    monkeypatch.setattr(train, "_criterion_value", criterion_value)
    return now


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return made_up(tmp_path_factory.mktemp("falling-rate") / "data")


def scripted_setting(folder, epochs=15, **changes):
    return training_setting(folder, name="plateau", epochs=epochs, learning_rate=1e-4,
                            validation_criterion='"cross-entropy"', **{**PLATEAU, **changes})


def test_the_rate_halves_on_the_fourth_epoch_without_improvement_and_stops_at_the_floor(
        data, tmp_path, scripted):
    record = run_training(read_manifest(data), input_setting(tmp_path), scripted_setting(tmp_path),
                          tmp_path / "run", seed=1, min_cell=0, progress=None)
    rates = {entry["epoch"]: entry[RATE] for entry in record["epochs"][1:]}
    assert all(rates[e] == 1e-4 for e in range(1, 6))
    assert all(rates[e] == 5e-5 for e in range(6, 10))
    assert all(rates[e] == 3e-5 for e in range(10, 16))     # 2.5e-5 is below the floor
    assert record["learning rate cut after epochs"] == [5, 9]
    assert RATE not in record["epochs"][0]                   # epoch 0: before any training
    # The checkpoint and the stopping rule are not driven by the schedule.
    assert record["chosen epoch"] == 10 and record["stopped early"] is False
    assert record["training setting"]["lr_schedule"] == "reduce-on-plateau"
    assert record["training setting"]["lr_min"] == 3e-5


def test_the_stopping_rule_still_ends_a_run_that_stalls(data, tmp_path, scripted):
    setting = scripted_setting(tmp_path, stop_after_epochs_without_improvement=10)
    record = run_training(read_manifest(data), input_setting(tmp_path), setting,
                          tmp_path / "run", seed=1, min_cell=0, progress=None)
    # Epoch 1 is the lowest until epoch 10, which improves just in time; then 11 to 15 stall.
    assert record["chosen epoch"] == 10 and record["epochs run"] == 15


def test_a_resumed_run_keeps_its_rate_and_its_count(data, tmp_path, scripted):
    manifest = read_manifest(data)
    full = scripted_setting(tmp_path)
    run_training(manifest, input_setting(tmp_path), full, tmp_path / "straight", seed=1,
                 min_cell=0, progress=None)
    # Cut after epoch 7, between the two cuts, with two epochs without improvement counted.
    scripted["epoch"] = 0                   # a new run starts before any epoch
    (tmp_path / "cut").mkdir()
    run_training(manifest, input_setting(tmp_path), scripted_setting(tmp_path / "cut", epochs=7),
                 tmp_path / "resumed", seed=1, min_cell=0, progress=None)
    last = tmp_path / "resumed" / "stays_on_data_machine" / "last.pt"
    state = weights_of(last)
    assert state["scheduler"]["num_bad_epochs"] == 2
    state["fingerprint"]["training setting"] = full.file_sha256
    torch.save(state, last)
    resumed = run_training(manifest, input_setting(tmp_path), full, tmp_path / "resumed", seed=1,
                           resume=True, min_cell=0, progress=None)
    straight = weights_of(tmp_path / "straight" / "stays_on_data_machine" / "last.pt")
    drop = ("minutes",)
    assert [{k: v for k, v in e.items() if k not in drop} for e in straight["history"]] == [
        {k: v for k, v in e.items() if k not in drop} for e in weights_of(last)["history"]]
    assert resumed["learning rate cut after epochs"] == [5, 9]


def test_a_real_run_with_the_schedule_records_its_rate(data, tmp_path):
    setting = training_setting(tmp_path, epochs=2, learning_rate=1e-4,
                               validation_criterion='"cross-entropy"', **PLATEAU)
    record = run_training(read_manifest(data), input_setting(tmp_path), setting, tmp_path / "run",
                          seed=1, min_cell=0, progress=None)
    assert [entry[RATE] for entry in record["epochs"][1:]] == [1e-4, 1e-4]
    assert record["learning rate cut after epochs"] == []

