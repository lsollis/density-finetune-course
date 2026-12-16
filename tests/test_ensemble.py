"""Tests of the ensemble, on made-up exams and made-up outputs only."""

import csv
import json
import shutil

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from density_finetune.config import combined_sha256, sha256_of
from density_finetune.ensemble import (ENSEMBLE, RELEASE_MEMBERS, VALIDATION_RECORD, combine,
                                       cross_entropy_of, main, mean_probabilities,
                                       released_words, validate)
from density_finetune.estimates import predicted_category, score
from density_finetune.manifest import read_manifest
from density_finetune.outputs import read_model_outputs
from density_finetune.runrecord import RunStopped
from density_finetune.synthetic import make_synthetic_dataset, write_made_up_run
from density_finetune.train import run_training
from test_train import input_setting, made_up, training_setting


def test_the_ensemble_is_the_mean_of_the_probabilities_not_of_the_logits():
    torch.manual_seed(0)
    logits = [torch.randn(7, 4), torch.randn(7, 4) * 3, torch.randn(7, 4)]
    labels = torch.tensor([0, 1, 2, 3, 2, 1, 0])
    # One seed: the value is the cross-entropy as training computes it.
    assert cross_entropy_of(mean_probabilities(logits[:1]), labels) == pytest.approx(
        float(F.cross_entropy(logits[0], labels)), abs=1e-6)
    mean = mean_probabilities(logits)
    expected = sum(F.softmax(x.double(), dim=1) for x in logits) / 3
    assert torch.allclose(mean, expected)
    assert not torch.allclose(mean, F.softmax(sum(logits).double() / 3, dim=1))
    # Its score is the mean of the seeds' scores; its category the highest mean probability.
    seeds = [score(F.softmax(x.double(), dim=1).numpy()) for x in logits]
    np.testing.assert_allclose(score(mean.numpy()), np.mean(seeds, axis=0))
    np.testing.assert_array_equal(predicted_category(mean.numpy()), mean.argmax(dim=1) + 1)
    # A mixture is never worse than its seeds on average (minus the log is convex).
    each = [cross_entropy_of(mean_probabilities([x]), labels) for x in logits]
    assert cross_entropy_of(mean, labels) <= np.mean(each) + 1e-12


def test_a_reference_probability_of_0_stops_and_is_not_clipped():
    probabilities = torch.tensor([[0.5, 0.5, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]],
                                 dtype=torch.float64)
    assert cross_entropy_of(probabilities, torch.tensor([0, 3])) == pytest.approx(
        -(np.log(0.5) + np.log(0.25)) / 2)
    with pytest.raises(RunStopped, match="probability 0"):
        cross_entropy_of(probabilities, torch.tensor([2, 3]))


def test_the_answer_is_in_the_words_of_25_8():
    assert released_words(True, 3, 3) == "released: the mean of three seeds"
    assert released_words(False, 3, 3) == "released: seed 3"


def test_the_combined_checksum_does_not_depend_on_the_order():
    assert combined_sha256(["b", "a", "c"]) == combined_sha256(["c", "b", "a"])
    assert combined_sha256(["a", "b"]) != combined_sha256(["a", "c"])


@pytest.fixture(scope="module")
def seeds(tmp_path_factory):
    """Two made-up runs of one setting, seeds 1 and 2, one epoch each."""
    tmp = tmp_path_factory.mktemp("ensemble")
    data = made_up(tmp / "data", n_women=6)
    setting = training_setting(tmp, validation_criterion='"cross-entropy"')
    runs = []
    for seed in (1, 2):
        run = tmp / "runs" / f"fc-seed{seed}"
        run_training(read_manifest(data), input_setting(tmp), setting, run, seed=seed,
                     min_cell=0, progress=None, manifest_sha256=sha256_of(data))
        runs.append(run)
    members = tuple(json.loads((run / "export" / "run_record.json").read_text(encoding="utf-8"))[
        "chosen weights"]["file sha256"][:16] for run in runs)
    return {"tmp": tmp, "data": data, "runs": runs, "members": members}


def test_the_validation_comparison_follows_the_rule(seeds, tmp_path):
    tmp, data, runs = seeds["tmp"], seeds["data"], seeds["runs"]
    record = validate(read_manifest(data), input_setting(tmp), runs, tmp_path / "out",
                      manifest_sha256=sha256_of(data), members=seeds["members"])
    assert record["stage"] == "ensemble validation"
    members = record["seeds"]
    assert [m["seed"] for m in members] == [1, 2]
    assert all(m["the two agree within 0.001"] == "agrees" for m in members)
    value = record[ENSEMBLE]["validation cross-entropy, full value"]
    # Never above the mean of its seeds (convexity), and the rule's word follows the values.
    assert value <= np.mean([m["validation cross-entropy, recomputed here"] for m in members]) + 1e-3
    chosen = record["the selected seed (lowest validation cross-entropy in its record)"]
    against = chosen["validation cross-entropy, recomputed here, full value"]
    assert record["the released model"] == (
        "released: the mean of two seeds" if value < against
        else f"released: seed {chosen['seed'].rsplit(' ', 1)[1]}")
    # Each seed's value, recomputed by the ensemble's own function, agrees with its record.
    for m in members:
        assert m["validation cross-entropy, recomputed here"] == pytest.approx(
            m["validation cross-entropy at the chosen epoch, as the run record gives it"],
            abs=1e-3)
    checksums = [json.loads((run / "export" / "run_record.json").read_text(encoding="utf-8"))[
        "chosen weights"]["file sha256"] for run in runs]
    assert record[ENSEMBLE]["weights, combined sha256 (the reading and the decision record use "
                            "it)"] == combined_sha256(checksums)
    text = (tmp_path / "out" / "export" / VALIDATION_RECORD).read_text(encoding="utf-8")
    assert "SYN-W" not in text and str(tmp) not in text


def test_the_comparison_stops_if_a_seed_does_not_agree_with_its_record(seeds, tmp_path):
    tmp, data, runs = seeds["tmp"], seeds["data"], seeds["runs"]
    changed = tmp_path / "changed"
    shutil.copytree(runs[1], changed)
    path = changed / "export" / "run_record.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["chosen epoch, validation measures"]["validation cross-entropy"] += 0.01
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RunStopped, match="does not agree with the run record"):
        validate(read_manifest(data), input_setting(tmp), [runs[0], changed], tmp_path / "out",
                 manifest_sha256=sha256_of(data), members=seeds["members"])
    assert not (tmp_path / "out").exists()
    with pytest.raises(RunStopped, match="given twice"):
        validate(read_manifest(data), input_setting(tmp), [runs[0], runs[0]], tmp_path / "o2",
                 manifest_sha256=sha256_of(data), members=seeds["members"])
    with pytest.raises(RunStopped, match="two seeds or more"):
        validate(read_manifest(data), input_setting(tmp), [runs[0]], tmp_path / "o3",
                 manifest_sha256=sha256_of(data))
    # Any weights other than the three listed seeds stop it, by default.
    with pytest.raises(RunStopped, match="not the seeds the ensemble names"):
        validate(read_manifest(data), input_setting(tmp), runs, tmp_path / "o4",
                 manifest_sha256=sha256_of(data))
    with pytest.raises(RunStopped, match="not the seeds the ensemble names"):
        validate(read_manifest(data), input_setting(tmp), runs, tmp_path / "o5",
                 manifest_sha256=sha256_of(data), members=seeds["members"] + ("0" * 16,))
    assert RELEASE_MEMBERS == ("5866102f834fb876", "80def8c4c7217f7a", "fe47f6b516b210e1")


def _inference_run(folder, manifest_path, probabilities, weights):
    run = write_made_up_run(folder, manifest_path, probabilities, weights=weights)
    with open(run / "stays_on_data_machine" / "not_scored.csv", "w", newline="",
              encoding="utf-8") as handle:
        csv.writer(handle).writerows([["exam_key", "reason"], ["SYN-X", "made-up reason"]])
    return run


def test_combine_writes_the_mean_of_the_probabilities_as_one_inference_run(tmp_path):
    manifest_path = make_synthetic_dataset(tmp_path / "data", n_women=3, height=60, width=40)
    keys = [exam.exam_key for exam in read_manifest(manifest_path).exams]
    rng = np.random.default_rng(4)
    made = [{key: tuple(rng.dirichlet(np.ones(4))) for key in keys} for _ in range(3)]
    runs = [_inference_run(tmp_path / f"seed{n}", manifest_path, made[n], f"w{n}")
            for n in range(3)]
    # The command takes only the three listed seeds.
    with pytest.raises(SystemExit, match="not the seeds the ensemble names"):
        main(["combine", *sum((["--run", str(run)] for run in runs), []),
              "--output-dir", str(tmp_path / "refused")])
    assert not (tmp_path / "refused").exists()
    members = ("w0", "w1", "w2")
    record = combine(runs, tmp_path / "ensemble", members=members)
    assert record["stage"] == "inference" and record["complete"] is True
    assert record["weights"]["file sha256"] == combined_sha256(["w0", "w1", "w2"])
    assert record["weights"]["seeds' weights, file sha256"] == ["w0", "w1", "w2"]

    # The reading, the one-category check, and the decision record read it as one model.
    outputs = read_model_outputs("all-ensemble:1+2+3", [tmp_path / "ensemble"])
    seeds = [read_model_outputs(f"all:{n}", [run]) for n, run in enumerate(runs, start=1)]
    assert set(outputs.exams) == set(keys)
    for key in keys:
        assert outputs.exams[key].score == pytest.approx(
            np.mean([s.exams[key].score for s in seeds]), abs=1e-6)
        np.testing.assert_allclose(outputs.exams[key].probabilities,
                                   np.mean([made[n][key] for n in range(3)], axis=0), atol=1e-7)
    text = (tmp_path / "ensemble" / "export" / "run_record.json").read_text(encoding="utf-8")
    assert "SYN-" not in text and str(tmp_path) not in text
    assert (tmp_path / "ensemble" / "stays_on_data_machine" / "not_scored.csv").read_text(
        encoding="utf-8").splitlines() == ["exam_key,reason", "SYN-X,made-up reason"]

    # Runs that did not score the same exams, or the same weights twice, stop it.
    fewer = dict(made[2])
    del fewer[keys[0]]
    other = _inference_run(tmp_path / "fewer", manifest_path, fewer, "w9")
    with pytest.raises(RunStopped, match="same exams"):
        combine([runs[0], other], tmp_path / "e2", members=None)
    with pytest.raises(RunStopped, match="given twice"):
        combine([runs[0], runs[0]], tmp_path / "e3", members=None)
    with pytest.raises(FileExistsError):
        combine(runs, tmp_path / "ensemble", members=members)


def test_the_decision_record_checks_the_seeds_of_an_ensemble():
    from density_finetune.decision import DecisionRecord, check_against_files

    def record(members):
        return DecisionRecord(values={
            "pairs_file": {"file_sha256": "p"}, "input_setting": {"file_sha256": "s"},
            "yardstick": {"record_sha256": "y"}, "reading_stage": {"code_commit": "c"},
            "fine_tuned": {"runs": [{"variant": "all-ensemble", "seed": "1+2+3",
                                     "weights_sha256": combined_sha256(["a", "b", "c"]),
                                     "member_weights_sha256": members}]}}, file_sha256="d")

    options = {"pairs_sha256": "p", "input_setting_sha256": "s", "yardstick_record_sha256": "y",
               "code_commit": "c",
               "weights_by_model": {"all-ensemble:1+2+3": combined_sha256(["a", "b", "c"])}}
    check_against_files(record(["c", "a", "b"]), **options)
    with pytest.raises(RunStopped, match="the seeds' weights of all-ensemble:1\\+2\\+3"):
        check_against_files(record(["a", "b", "x"]), **options)
