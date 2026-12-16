"""The training stage: fine-tune the pretrained model.

    python -m density_finetune.train --manifest PATH --input-setting FILE
                                     --training-setting FILE --seed N --output-dir DIR
                                     [--image-root DIR] [--device cpu|cuda|cuda:N]
                                     [--exams-per-forward N] [--workers N] [--min-cell N]
                                     [--resume] [--no-split-check]

One run trains one variant with one seed. It trains on the women in the `train` set and chooses
its checkpoint on the `validation` set. It never opens an image of anyone else: not a test woman,
not a development woman, not a woman in no set.

It writes two folders:

    stays_on_data_machine/   best.pt (weights of the chosen epoch; pass to inference with
                             --weights), last.pt (for --resume), and not_used.csv (training
                             and validation exams left out, with the reason).
    export/                  run_record.json: the settings, variant, seed, validation
                             criterion, code commit, environment, counts, and the loss and
                             validation measures for every epoch (and the learning rate, if
                             it changes).

Before reading anything, the run checks that no woman with both implant and no-implant exams is
in training or validation, and stops if one is. `--no-split-check` turns this off, and the run
record says so.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    ConfigError,
    InputSetting,
    TrainingSetting,
    load_input_setting,
    load_training_setting,
    sha256_of,
)
from .data import ExamDataset, batches
from .images import VIEWS
from .manifest import (DENSITY_LETTERS, Exam, Manifest, mask,
                       read_manifest)
from .measures import quadratic_weighted_kappa
from .model import forward_logits, load_pretrained_cnn, select_trainable
from .pairing import SplitError, check_split
from .runrecord import RunStopped, code_version, environment, now, stop_on_repeated_views
from .upstream import pretrained_cnn_weights

SERVER_ONLY = "stays_on_data_machine"
EXPORT = "export"

NOT_AN_IMPLANT_EXAM = "not an implant exam, and the training setting uses implant exams only"
NO_REFERENCE = "no reference density"

SPLIT_CHECK_PASSED = ("run and passed: no woman with exams of both implant statuses is in "
                      "training or validation")
SPLIT_CHECK_OFF = "turned off with --no-split-check"


def _epoch_seed(seed: int, epoch: int) -> int:
    return seed * 1_000_003 + epoch


def _exams_of_set(manifest: Manifest, set_name: str, exams_used: str):
    """The exams of one set that the run uses, and the others with the reason they are not."""
    used: list[Exam] = []
    not_used: list[tuple[Exam, str]] = []
    for exam in manifest.all_exams:
        if exam.set != set_name:
            continue
        if exam.not_scorable:
            not_used.append((exam, exam.not_scorable))
        elif exams_used == "implant exams" and not exam.implant:
            not_used.append((exam, NOT_AN_IMPLANT_EXAM))
        elif exam.density_reference is None:
            not_used.append((exam, NO_REFERENCE))
        else:
            used.append(exam)
    return used, not_used


def class_weights(labels: list[int], weighting: str) -> torch.Tensor | None:
    """The weight of each reference category in the loss, or None for no weighting.

    "inverse frequency": N / (K * n) for a category with n of the N exams, K being the number of
    categories present. The weights average to 1 over the exams, so the loss keeps its scale.
    A category with no exam has weight 0; it never enters the loss.
    """
    if weighting == "none":
        return None
    counts = np.bincount(labels, minlength=len(DENSITY_LETTERS)).astype(np.float64)
    present = int((counts > 0).sum())
    weights = np.zeros_like(counts)
    weights[counts > 0] = counts.sum() / (present * counts[counts > 0])
    return torch.tensor(weights, dtype=torch.float32)


def _criterion_value(logits: torch.Tensor, labels: torch.Tensor, criterion: str) -> float | None:
    if len(labels) == 0:
        return None
    if criterion == "cross-entropy":
        return float(F.cross_entropy(logits, labels))
    return quadratic_weighted_kappa(labels.tolist(), logits.argmax(dim=1).tolist())


def _is_better(value: float | None, best: float | None, criterion: str) -> bool:
    """Whether an epoch's value beats the best so far. A value that is not defined never does;
    a defined value beats one that is not. Equal values do not: the earlier epoch is kept."""
    if value is None:
        return False
    if best is None:
        return True
    return value < best if criterion == "cross-entropy" else value > best


@torch.no_grad()
def evaluate(model: torch.nn.Module, exams: list[Exam], input_setting: InputSetting,
             device: torch.device, exams_per_forward: int = 1, workers: int = 0):
    """Score exams with no noise, no dropout, and no shift.

    Returns (values before the softmax, reference categories, failed), the first two for the
    exams that could be prepared, in order; `failed` maps a place in `exams` to its reason.
    """
    model.eval()
    dataset = ExamDataset(exams, input_setting)
    all_logits, all_labels, failed = [], [], {}
    for views, labels, _, failures in batches(dataset, range(len(exams)), exams_per_forward,
                                               workers):
        failed.update(failures)
        if views is None:
            continue
        tensors = {view: views[view].to(device) for view in VIEWS}
        all_logits.append(forward_logits(model, tensors).float().cpu())
        all_labels.append(labels)
    if not all_logits:
        return torch.zeros((0, len(DENSITY_LETTERS))), torch.zeros(0, dtype=torch.long), failed
    return torch.cat(all_logits), torch.cat(all_labels), failed


def _train_one_epoch(model, optimizer, parameters, exams, input_setting, setting, weights,
                     *, seed, epoch, device, exams_per_forward, workers):
    """One pass over the training exams. Returns (mean loss per exam, steps, exams, failed)."""
    model.train()
    torch.manual_seed(_epoch_seed(seed, epoch))
    noise = torch.Generator(device=device)
    noise.manual_seed(_epoch_seed(seed, epoch) + 1)
    order = np.random.default_rng([seed, epoch]).permutation(len(exams)).tolist()
    dataset = ExamDataset(exams, input_setting, setting.crop_shift_max, seed, epoch)

    loss_sum, n_exams, n_steps, pending, failed = 0.0, 0, 0, 0, {}

    def step():
        nonlocal pending, n_steps
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.div_(pending)   # the mean over the exams of this step
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        pending, n_steps = 0, n_steps + 1

    optimizer.zero_grad(set_to_none=True)
    per_forward = min(exams_per_forward, setting.batch_size)
    for views, labels, _, failures in batches(dataset, order, per_forward, workers):
        failed.update(failures)
        if views is None:
            continue
        start = 0
        while start < len(labels):
            # Never let one forward pass run over the end of an optimizer step.
            stop = min(len(labels), start + setting.batch_size - pending)
            tensors = {view: views[view][start:stop].to(device) for view in VIEWS}
            if setting.input_noise_sd > 0:
                tensors = {
                    view: tensor + setting.input_noise_sd * torch.randn(
                        tensor.shape, generator=noise, device=device, dtype=tensor.dtype)
                    for view, tensor in tensors.items()}
            loss = F.cross_entropy(forward_logits(model, tensors), labels[start:stop].to(device),
                                   weight=weights, reduction="sum")
            loss.backward()
            loss_sum += float(loss.detach())
            n_exams += stop - start
            pending += stop - start
            start = stop
            if pending == setting.batch_size:
                step()
    if pending:
        step()
    return (loss_sum / n_exams if n_exams else None), n_steps, n_exams, failed


#: With a falling rate, each epoch's line gives the rate in force in it, and
#: whether the rate was cut after it.
RATE = "learning rate in this epoch"
RATE_CUT = "rate cut after this epoch"

#: A record prints every measure to four places (20.10's two places for
#: kappa are withdrawn). The cross-entropy and the training loss keep all their places.
KAPPA_PLACES = 4


def _for_export(history: list[dict]) -> list[dict]:
    """The epoch-by-epoch values as they leave the data machine: model performance, printed
    exactly, the validation kappa to four places. The epoch is chosen on
    the values as computed, not on these."""
    exported = []
    for entry in history:
        entry = dict(entry)
        for key in entry:
            if key.endswith("kappa") and isinstance(entry[key], float):
                entry[key] = round(entry[key], KAPPA_PLACES)
        exported.append(entry)
    return exported


def run_training(
    manifest: Manifest,
    input_setting: InputSetting,
    training_setting: TrainingSetting,
    output_dir: str | Path,
    *,
    seed: int,
    device: torch.device | str = "cpu",
    exams_per_forward: int = 1,
    workers: int = 0,
    min_cell: int = 5,
    split_check: bool = True,
    resume: bool = False,
    manifest_sha256: str | None = None,
    weights_path: str | Path | None = None,
    progress=print,
) -> dict:
    """Fine-tune one variant with one seed and write the outputs. Returns the run record.

    Raises `RunStopped` if the seed is not one the training setting names, if an exam lists a
    view more than once, if the split check fails, if there is no training or no validation exam to use, or if `resume` is asked for a
    run made with other settings; and `FileExistsError` if the output folder already holds a
    run and `resume` is not asked for.
    """
    setting = training_setting
    if seed not in setting.seeds:
        raise RunStopped(f"Seed {seed} is not one of the seeds the training setting names "
                         f"({', '.join(map(str, setting.seeds))}).")
    if exams_per_forward < 1:
        raise RunStopped("exams_per_forward must be at least 1.")
    stop_on_repeated_views(manifest)
    if split_check:
        try:
            check_split(manifest)
        except SplitError as problem:
            raise RunStopped(f"Nothing was trained. {problem}") from None

    output_dir = Path(output_dir)
    server_only, export = output_dir / SERVER_ONLY, output_dir / EXPORT
    last_path, best_path = server_only / "last.pt", server_only / "best.pt"
    if resume:
        if not last_path.is_file():
            raise RunStopped("There is nothing to resume in the output folder.")
    elif server_only.exists() or export.exists():
        raise FileExistsError("The output folder already holds a run. Give a new folder, "
                              "or use --resume to continue this one.")

    train_exams, train_not_used = _exams_of_set(manifest, "train", setting.exams_used)
    validation_exams, validation_not_used = _exams_of_set(manifest, "validation",
                                                          setting.exams_used)
    if not train_exams or not validation_exams:
        raise RunStopped(
            f"Nothing was trained: {len(train_exams)} training exams and "
            f"{len(validation_exams)} validation exams can be used. Both must be above 0.")

    device = torch.device(device)
    torch.backends.cudnn.benchmark = False
    start_weights = Path(weights_path) if weights_path is not None else pretrained_cnn_weights()
    fingerprint = {
        "training setting": setting.file_sha256, "input setting": input_setting.file_sha256,
        "manifest": manifest_sha256 or "", "seed": seed,
        "weights at the start": sha256_of(start_weights),
        "split check": split_check,
    }

    model = load_pretrained_cnn(device, start_weights, dropout=setting.dropout)
    trained_names = select_trainable(model, setting.variant)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=setting.learning_rate)
    # The falling rate. With no schedule nothing below differs from a run
    # made before the schedule existed.
    scheduler = None
    if setting.lr_schedule == "reduce-on-plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=setting.lr_factor, patience=setting.lr_patience,
            min_lr=setting.lr_min, threshold=0.0, cooldown=0)
    weights = class_weights([exam.density_reference for exam in train_exams],
                            setting.class_weighting)
    weights_on_device = None if weights is None else weights.to(device)
    criterion = setting.validation_criterion

    record: dict = {
        "stage": "training",
        "started (UTC)": now(),
        "complete": False,
        "limitation": input_setting.limitation_line,
        "code": code_version(),
        "variant": setting.variant,
        "seed": seed,
        "validation criterion": criterion,
        "training setting": setting.as_record(),
        "input setting": input_setting.as_record(),
        "split check": SPLIT_CHECK_PASSED if split_check else SPLIT_CHECK_OFF,
        "weights at the start": {
            "kind": "pretrained (upstream)" if weights_path is None else "given by --weights",
            "file sha256": fingerprint["weights at the start"],
        },
        "trained": {
            "tensors": len(trained_names),
            "values": sum(p.numel() for p in parameters),
            "of all values": sum(p.numel() for p in model.parameters()),
        },
        "manifest": {"file sha256": manifest_sha256, **manifest.counts(min_cell=min_cell)},
        "minimum cell size, for counts that describe the women only": min_cell,
        "exams per forward pass": min(exams_per_forward, setting.batch_size),
        "data loading processes": workers,
        "environment": environment(device),
        "women whose images this stage opens": "training and validation women only",
        "times resumed": 0,
    }

    history: list[dict] = []
    best = {"epoch": None, "value": None}
    failed: dict[str, str] = {}      # exam key -> reason found when the images were prepared
    without_improvement = 0
    first_epoch = 1

    def note_failures(exams: list[Exam], failures: dict[int, str]) -> None:
        for index, reason in failures.items():
            failed[exams[index].exam_key] = reason

    def validate() -> dict:
        """Both validation measures, whichever of them is the criterion."""
        logits, labels, failures = evaluate(model, validation_exams, input_setting, device,
                                            exams_per_forward, workers)
        note_failures(validation_exams, failures)
        return {f"validation {name}": _criterion_value(logits, labels, name)
                for name in ("cross-entropy", "quadratic-weighted kappa")}

    if resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise RunStopped("The run in the output folder was made with another manifest, "
                             "setting, seed, or starting weights. It is not resumed.")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        history, best, failed = state["history"], state["best"], state["failed"]
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        without_improvement = state["epochs without improvement"]
        first_epoch = state["epoch"] + 1
        record["started (UTC)"] = state["started"]
        record["times resumed"] = state["times resumed"] + 1
    else:
        server_only.mkdir(parents=True)
        export.mkdir(parents=True)
        history.append({"epoch": 0, "note": "before any training", **validate()})

    def write_outputs(complete: bool, stopped_early: bool = False) -> None:
        n_failed = Counter()
        with open(server_only / "not_used.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("exam_key", "set", "reason"))
            for exam, reason in train_not_used + validation_not_used:
                writer.writerow((exam.exam_key, exam.set, reason))
            for exam in train_exams + validation_exams:
                if exam.exam_key in failed:
                    writer.writerow((exam.exam_key, exam.set, failed[exam.exam_key]))
                    n_failed[(exam.set, failed[exam.exam_key])] += 1

        def counts(set_name, used, not_used):
            usable = [exam for exam in used if exam.exam_key not in failed]
            reasons = Counter(reason for _, reason in not_used)
            reasons.update({reason: n for (name, reason), n in n_failed.items()
                            if name == set_name})
            in_the_set = len(used) + len(not_used)
            # Exams, their reasons, and their categories are exact; the count of
            # women describes the women and keeps the minimum cell.
            return {
                "exams in the set": in_the_set,
                "exams used": len(usable),
                "exams not used, by reason": dict(sorted(reasons.items())),
                "women with an exam used": mask(len({e.woman_key for e in usable}), min_cell),
                "exams used, by reference category": {
                    letter: sum(e.density_reference == k for e in usable)
                    for k, letter in enumerate(DENSITY_LETTERS)},
            }

        record["counts"] = {
            "training": counts("train", train_exams, train_not_used),
            "validation": counts("validation", validation_exams, validation_not_used),
        }
        if weights is None:
            record["class weights"] = "none"
        else:
            record["class weights"] = {
                letter: round(float(weights[k]), 4) for k, letter in enumerate(DENSITY_LETTERS)}
        record["epochs"] = _for_export(history)
        record["epochs run"] = history[-1]["epoch"]
        record["chosen epoch"] = best["epoch"]
        record["chosen epoch, validation measures"] = next(
            ({key: value for key, value in entry.items() if key.startswith("validation")}
             for entry in record["epochs"] if entry["epoch"] == best["epoch"]), None)
        record["chosen epoch, rule"] = (
            f"the epoch from 1 on with the best validation {criterion}; the earlier epoch on a "
            "tie; epoch 0 (before any training) is shown but never chosen. The epoch is chosen "
            "on the values as computed; the kappa is written here to four places")
        if scheduler is not None:
            record["learning rate cut after epochs"] = [
                entry["epoch"] for entry in history if entry.get(RATE_CUT)]
        record["stopped early"] = stopped_early
        record["complete"] = complete
        if complete:
            record["finished (UTC)"] = now()
            record["chosen weights"] = {"file": "best.pt", "file sha256": sha256_of(best_path)}
        with open(export / "run_record.json", "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)

    stopped_early = False
    for epoch in range(first_epoch, setting.epochs + 1):
        began = time.monotonic()
        rate = optimizer.param_groups[0]["lr"]
        loss, n_steps, n_trained, failures = _train_one_epoch(
            model, optimizer, parameters, train_exams, input_setting, setting,
            weights_on_device, seed=seed, epoch=epoch, device=device,
            exams_per_forward=exams_per_forward, workers=workers)
        note_failures(train_exams, failures)
        measures = validate()
        value = measures[f"validation {criterion}"]
        history.append({
            "epoch": epoch,
            "training loss (mean per exam, with noise and dropout on)": loss,
            **measures,
            "optimizer steps": n_steps,
            "minutes": round((time.monotonic() - began) / 60, 2),
        })
        if scheduler is not None and measures["validation cross-entropy"] is not None:
            # Stepped once after each epoch's validation, from epoch 1 on, with that epoch's
            # validation cross-entropy, whatever the criterion of the checkpoint.
            scheduler.step(measures["validation cross-entropy"])
            history[-1][RATE] = rate
            history[-1][RATE_CUT] = optimizer.param_groups[0]["lr"] < rate
        if best["epoch"] is None or _is_better(value, best["value"], criterion):
            best = {"epoch": epoch, "value": value}
            torch.save(model.state_dict(), best_path)
            without_improvement = 0
        else:
            without_improvement += 1
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
            "history": history, "best": best, "failed": failed, "fingerprint": fingerprint,
            "epochs without improvement": without_improvement,
            "started": record["started (UTC)"], "times resumed": record["times resumed"],
            **({"scheduler": scheduler.state_dict()} if scheduler is not None else {}),
        }, last_path)
        patience = setting.stop_after_epochs_without_improvement
        stopped_early = bool(patience) and without_improvement >= patience
        write_outputs(complete=False)
        if progress:
            progress(json.dumps(record["epochs"][-1]))
        if stopped_early:
            break

    write_outputs(complete=True, stopped_early=stopped_early and history[-1]["epoch"] < setting.epochs)
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True, help="the manifest (CSV)")
    parser.add_argument("--input-setting", required=True,
                        help="the input setting (a TOML file under configs/input/)")
    parser.add_argument("--training-setting", required=True,
                        help="the training setting (a TOML file under configs/training/)")
    parser.add_argument("--seed", type=int, required=True,
                        help="one of the seeds the training setting names")
    parser.add_argument("--output-dir", required=True, help="a new folder for this run")
    parser.add_argument("--image-root", default=None,
                        help="folder that relative image paths are taken from")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="cpu, cuda, or cuda:N (default: cuda if there is one)")
    parser.add_argument("--exams-per-forward", type=int, default=1,
                        help="exams sent through the model at once; gradients are added up "
                             "until the setting's batch size is reached (default 1)")
    parser.add_argument("--workers", type=int, default=0,
                        help="processes that read and prepare images (default 0: none extra)")
    parser.add_argument("--min-cell", type=int, default=5,
                        help="counts that describe the women, from 1 to N-1, are replaced by "
                             "'fewer than N' (default 5); every other count is exact "
                             "")
    parser.add_argument("--resume", action="store_true",
                        help="continue the run in the output folder after its last full epoch")
    parser.add_argument("--no-split-check", action="store_true",
                        help="do not stop when a woman with exams of both implant statuses is "
                             "in training or validation; the run record says the check was off")
    args = parser.parse_args(argv)

    manifest = read_manifest(args.manifest, image_root=args.image_root)
    try:
        record = run_training(
            manifest, load_input_setting(args.input_setting),
            load_training_setting(args.training_setting), args.output_dir,
            seed=args.seed, device=args.device, exams_per_forward=args.exams_per_forward,
            workers=args.workers, min_cell=args.min_cell,
            split_check=not args.no_split_check, resume=args.resume,
            manifest_sha256=sha256_of(args.manifest),
        )
    except (RunStopped, ConfigError) as problem:
        raise SystemExit(str(problem)) from None
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
