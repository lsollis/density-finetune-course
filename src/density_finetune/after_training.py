"""Extra checks on training runs that have already finished.

    python -m density_finetune.after_training --manifest PATH --input-setting FILE
                                              --run DIR [--run DIR ...] --output-dir DIR
                                              [--image-root DIR] [--device cpu|cuda|cuda:N]
                                              [--describe-unclear-images N]
                                              [--exams-per-forward N] [--workers N]
                                              [--min-cell N]

A training run's own record leaves out a few things that are useful when reading the results.
This command adds them without retraining: it opens each run's record and chosen weights, changes
nothing, and writes to a new output folder. It reports:

1. For the training and validation sets: the number of women and exams, exams by reference
   category, exams left out and why (for example an image smaller than the crop), women left
   with no usable exam, and exams with an unclear grey scale (these are trained on as stored).
   These depend on the manifest, the input setting, and which exams a setting uses, not on the
   run, so they are counted once per kind of exams used.
2. For each run, the confusion matrix of the validation exams at the chosen epoch (`best.pt`),
   with row and column totals.
3. For each run, the validation cross-entropy recomputed from `best.pt`, beside the value in
   the record, to confirm the saved weights really are the chosen epoch's.

To check that a fine-tuned model does not put almost every exam in one category, run the
`yardstick` command on its inference outputs with `--model-name VARIANT:SEED`.

Only training and validation images are opened. The output,
`export/after_training_record.json`, holds no identifier, no path, and no single exam's output.
Model measures and counts of exams are exact; counts of women from 1 to 4 are printed as "fewer
than 5".
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import ConfigError, InputSetting, load_input_setting, sha256_of
from .manifest import DENSITY_LETTERS, Exam, Manifest, mask, read_manifest
from .model import load_pretrained_cnn
from .preprocess import UNCLEAR_GREY_SCALE, NotScorable, load_exam_views
from .runrecord import RunStopped, code_version, environment, now
from .train import EXPORT, SERVER_ONLY, _exams_of_set, evaluate

RUN_RECORD = "run_record.json"
RECORD = "after_training_record.json"
SETS = (("training", "train"), ("validation", "validation"))
#: The recomputed validation cross-entropy agrees with the record's within this.
AGREES_WITHIN = 1e-3

UNCLEAR_EXAMS = ("exams prepared that hold an image whose grey scale is unclear ("
                 "trained on as stored)")
WOMEN = "women of the set"
WOMEN_LEFT = "women with no exam the runs use"
EXAMS = "exams of the set"
EXAMS_BY_CATEGORY = "exams of the set, by reference category"
LEFT_OUT = "exams the runs leave out"
NOT_PREPARED = "exams the runs leave out, by reason"
B4_TABLE = ("validation exams at the chosen epoch, by reference category (rows) and predicted "
            "category (columns)")
ROW_TOTAL = "exams scored"
COLUMN_TOTALS = "all reference categories"
NOT_SCORED = "validation exams not scored"
#: The four categories, each apart.
CATEGORIES = tuple(DENSITY_LETTERS)
NO_CATEGORY = "no reference category"
RULE = ("exact, except the counts of women, "
        "which keep the minimum cell size")


def category(value: int | None) -> str:
    """A reference or predicted category as printed: its letter."""
    return NO_CATEGORY if value is None else DENSITY_LETTERS[value]


class _Prepared(Dataset):
    """Each exam's outcome when prepared: its reason if it cannot be, else whether it holds an
    unclear image. No image leaves the worker."""

    def __init__(self, exams: list[Exam], input_setting: InputSetting):
        self.exams, self.input_setting = exams, input_setting

    def __len__(self) -> int:
        return len(self.exams)

    def __getitem__(self, index: int) -> tuple[str | None, bool]:
        exam, marks = self.exams[index], set()
        try:
            load_exam_views(exam.image_paths, self.input_setting.preparation,
                            self.input_setting.image_mode,
                            value_bits=self.input_setting.value_bits, marks=marks)
        except NotScorable as problem:
            return problem.reason, False
        return None, UNCLEAR_GREY_SCALE in marks


def count_by_set(manifest: Manifest, input_setting: InputSetting, exams_used: str,
                 min_cell: int, workers: int = 0,
                 describe_unclear_images: int | None = None) -> dict:
    """Part 1: each set's own counts, the exams and women left out, and the exams with an
    unclear image. Exact, but for the counts of women, masked at `min_cell`."""
    result, unclear_by_set = {}, {}
    for label, set_name in SETS:
        used, not_used = _exams_of_set(manifest, set_name, exams_used)
        of_set = [exam for exam in manifest.all_exams if exam.set == set_name]
        loader = DataLoader(_Prepared(used, input_setting), batch_size=None,
                            num_workers=workers)
        reasons: Counter = Counter(reason for _, reason in not_used)
        women_kept: set = set()
        unclear = 0
        for exam, (reason, holds_unclear) in zip(used, loader):
            if reason is not None:
                reasons[reason] += 1
                continue
            women_kept.add(exam.woman_key)
            unclear += bool(holds_unclear)
        women = {exam.woman_key for exam in of_set}
        left = sum(reasons.values())
        by_category = Counter(category(exam.density_reference) for exam in of_set)
        result[label] = {
            WOMEN: mask(len(women), min_cell),
            WOMEN_LEFT: mask(len(women - women_kept), min_cell),
            EXAMS: len(of_set),
            EXAMS_BY_CATEGORY: {name: by_category[name] for name in (*CATEGORIES, NO_CATEGORY)
                                if name in CATEGORIES or by_category[name]},
            LEFT_OUT: left,
            NOT_PREPARED: dict(sorted(reasons.items())),
            UNCLEAR_EXAMS: unclear,
        }
        unclear_by_set[label] = unclear
    if describe_unclear_images is not None:
        # Images and exams are counted differently (an exam may hold more than one such image),
        # so this is a bound, not a sum: printed for the reader, never a mask.
        for label in result:
            result[label]["unclear images in the describe record, all sets"] = (
                describe_unclear_images)
    return result


def category_table(reference: list[int], predicted: list[int]) -> dict:
    """Part 2: the validation exams by reference category (rows) and predicted category
    (columns), four by four, each row with its total and a row of column totals. Exact."""
    table = {}
    for row in range(len(CATEGORIES)):
        counts = {f"predicted {CATEGORIES[column]}": sum(
            1 for ref, pred in zip(reference, predicted) if ref == row and pred == column)
            for column in range(len(CATEGORIES))}
        table[f"reference {CATEGORIES[row]}"] = {ROW_TOTAL: sum(counts.values()), **counts}
    table[COLUMN_TOTALS] = {
        ROW_TOTAL: len(reference),
        **{f"predicted {CATEGORIES[column]}": sum(1 for pred in predicted if pred == column)
           for column in range(len(CATEGORIES))}}
    return table


def _read_run(run_dir: Path, manifest_sha256: str, input_setting: InputSetting) -> dict:
    """The run's record, checked: complete, the same manifest and input setting, and a
    `best.pt` whose checksum is the one the record gives."""
    path = run_dir / EXPORT / RUN_RECORD
    if not path.is_file():
        raise RunStopped(f"A run folder given holds no {EXPORT}/{RUN_RECORD}.")
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    name = record.get("training setting", {}).get("name", "a run")
    if not record.get("complete") or "chosen weights" not in record:
        raise RunStopped(f"The run {name}, seed {record.get('seed')}, has not ended. "
                         "Give finished runs only.")
    if record.get("manifest", {}).get("file sha256") != manifest_sha256:
        raise RunStopped(f"The run {name} was made with another manifest. Give the manifest "
                         "it was trained from.")
    if record.get("input setting", {}).get("file sha256") != input_setting.file_sha256:
        raise RunStopped(f"The run {name} was made with another input setting.")
    best = run_dir / SERVER_ONLY / "best.pt"
    if not best.is_file() or sha256_of(best) != record["chosen weights"]["file sha256"]:
        raise RunStopped(f"The chosen weights of the run {name} are missing or are not the "
                         "file its record names.")
    return record


def _recorded_cross_entropy(record: dict) -> float | None:
    value = (record.get("chosen epoch, validation measures") or {}).get(
        "validation cross-entropy")
    return value if isinstance(value, float) else None


def after_training(manifest: Manifest, input_setting: InputSetting, run_dirs: list,
                   output_dir, *, manifest_sha256: str, device: str = "cpu",
                   exams_per_forward: int = 4, workers: int = 0, min_cell: int = 5,
                   describe_unclear_images: int | None = None) -> dict:
    output_dir = Path(output_dir)
    if (output_dir / EXPORT / RECORD).exists():
        raise FileExistsError("The output folder already holds a record. Give a new folder.")
    runs = [(Path(d), _read_run(Path(d), manifest_sha256, input_setting)) for d in run_dirs]
    names = [(r["training setting"]["name"], r["seed"]) for _, r in runs]
    if len(set(names)) != len(names):
        raise RunStopped("The same run (setting and seed) is given twice.")

    by_exams_used = {}
    for _, record in runs:
        exams_used = record["training setting"]["exams_used"]
        if exams_used not in by_exams_used:
            by_exams_used[exams_used] = count_by_set(manifest, input_setting, exams_used,
                                                     min_cell, workers, describe_unclear_images)

    of_validation = [exam for exam in manifest.all_exams if exam.set == "validation"]
    results = []
    for run_dir, record in runs:
        setting = record["training setting"]
        validation, _ = _exams_of_set(manifest, "validation", setting["exams_used"])
        model = load_pretrained_cnn(device, run_dir / SERVER_ONLY / "best.pt")
        logits, labels, failed = evaluate(model, validation, input_setting,
                                          torch.device(device), exams_per_forward, workers)
        reference = labels.tolist()
        predicted = logits.argmax(dim=1).tolist()
        recomputed = float(F.cross_entropy(logits, labels)) if len(labels) else None
        recorded = _recorded_cross_entropy(record)
        if recomputed is None or recorded is None:
            agreement = "not compared: a value is missing or withheld"
        else:
            agreement = ("agrees" if math.isclose(recomputed, recorded, abs_tol=AGREES_WITHIN)
                         else "differs: find out why before this run is read")
        results.append({
            "training setting": setting["name"],
            "variant": record["variant"],
            "learning rate": setting["learning_rate"],
            "seed": record["seed"],
            "chosen epoch": record["chosen epoch"],
            "chosen weights, file sha256": record["chosen weights"]["file sha256"],
            "training run's code commit": record.get("code", {}).get("commit"),
            NOT_SCORED: len(of_validation) - len(labels),
            B4_TABLE: category_table(reference, predicted),
            "validation cross-entropy, recomputed from best.pt": (
                None if recomputed is None else round(recomputed, 4)),
            "validation cross-entropy at the chosen epoch, as the run record gives it": (
                None if recorded is None else round(recorded, 4)),
            f"the two agree within {AGREES_WITHIN}": agreement,
        })
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    record = {
        "stage": "after training",
        "written (UTC)": now(),
        "code": code_version(),
        "environment": environment(device),
        "limitation": input_setting.limitation_line,
        "manifest": {"file sha256": manifest_sha256},
        "input setting": {"name": input_setting.name,
                          "file sha256": input_setting.file_sha256},
        "minimum cell size, for the counts of women only": min_cell,
        "rule for what this record prints": RULE,
        "women whose images this stage opens": "training and validation women only",
        "counts by set (one block for each kind of exams used)": (
            by_exams_used),
        "runs": results,
    }
    (output_dir / EXPORT).mkdir(parents=True, exist_ok=True)
    with open(output_dir / EXPORT / RECORD, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True, help="the manifest the runs trained from")
    parser.add_argument("--input-setting", required=True,
                        help="the input setting the runs used (a TOML file)")
    parser.add_argument("--run", dest="runs", action="append", required=True,
                        help="a finished training run's folder; may be given more than once")
    parser.add_argument("--output-dir", required=True, help="a new folder for the record")
    parser.add_argument("--image-root", default=None,
                        help="the folder image paths in the manifest are relative to")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="cpu, cuda, or cuda:N")
    parser.add_argument("--exams-per-forward", type=int, default=4,
                        help="exams in one forward pass (default 4)")
    parser.add_argument("--workers", type=int, default=0,
                        help="processes that read images (default 0: the main process)")
    parser.add_argument("--min-cell", type=int, default=5,
                        help="counts of women from 1 to N-1 are replaced by 'fewer than N' "
                             "(default 5); nothing else is masked")
    parser.add_argument("--describe-unclear-images", type=int, default=None,
                        help="optional: the describe record's count of images whose grey scale "
                             "is unclear, over every set (44), printed beside the exams")
    args = parser.parse_args(argv)
    if args.describe_unclear_images is not None and args.describe_unclear_images < 0:
        parser.error("--describe-unclear-images is a count of images, 0 or more")
    try:
        manifest = read_manifest(args.manifest, image_root=args.image_root)
        record = after_training(manifest, load_input_setting(args.input_setting), args.runs,
                                args.output_dir, manifest_sha256=sha256_of(args.manifest),
                                device=args.device, exams_per_forward=args.exams_per_forward,
                                workers=args.workers, min_cell=args.min_cell,
                                describe_unclear_images=args.describe_unclear_images)
    except (RunStopped, ConfigError, FileExistsError) as problem:
        raise SystemExit(str(problem)) from None
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
