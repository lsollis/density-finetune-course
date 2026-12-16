"""The ensemble: the mean of three seeds' probabilities, used as one model.

    python -m density_finetune.ensemble validate --manifest PATH --input-setting FILE
                                                 --run DIR --run DIR [--run DIR ...]
                                                 --output-dir DIR [--image-root DIR]
                                                 [--device cpu|cuda|cuda:N]
                                                 [--exams-per-forward N] [--workers N]
    python -m density_finetune.ensemble combine --run DIR --run DIR [--run DIR ...]
                                                --output-dir DIR

The released model is either a single seed or the average of the three seeds of the best
setting, whichever has the lower validation cross-entropy. For each exam the ensemble's
probabilities are the mean of the seeds' probabilities (after the softmax); its score is
therefore the mean of the seeds' scores, and its predicted category is the one with the highest
mean probability.

`validate` takes the seeds' training run folders. It scores the validation exams with each
seed's `best.pt`, exactly as `after_training` does, and stops if any seed's recomputed
validation cross-entropy differs from its record by more than 0.001. It then computes the
ensemble's validation cross-entropy and compares it with the best single seed's from the same
run. The ensemble is released only if its value is strictly lower. It writes
`export/ensemble_validation_record.json`.

`combine` takes the seeds' inference run folders and writes one folder in the form of an
inference run, with the mean probabilities for each exam. Its record carries one combined
checksum of the seeds' weights, so the yardstick, the decision record, and the reading treat it
as one model. It needs no GPU and opens no image.

Safeguards: each seed's value is recomputed with the same function as the ensemble's; both
subcommands accept only the three listed seeds (`RELEASE_MEMBERS`); a reference category with
probability 0 stops the comparison rather than being clipped; and `validate` prints its answer
last, "released: the mean of three seeds" or "released: seed 3".
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .after_training import AGREES_WITHIN, _read_run, _recorded_cross_entropy
from .config import ConfigError, combined_sha256, load_input_setting, sha256_of
from .infer import EXPORT, PREDICTION_COLUMNS, SERVER_ONLY
from .manifest import DENSITY_LETTERS, Manifest, read_manifest
from .model import load_pretrained_cnn
from .runrecord import RunStopped, code_version, environment, now
from .train import _exams_of_set, evaluate

VALIDATION_RECORD = "ensemble_validation_record.json"
# The three seeds of `all` at the fixed rate, by the first 16
# characters of their chosen weights' checksums. One ensemble only: both
# subcommands stop on any other weights. The tests give their own made-up checksums.
RELEASE_MEMBERS = ("5866102f834fb876", "80def8c4c7217f7a", "fe47f6b516b210e1")
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}
RULE = ("the ensemble is the released model if its validation cross-entropy "
        "is strictly lower, on the full values, than the value recomputed in this run for the "
        "selected seed (the one with the lowest validation cross-entropy in its record); "
        "otherwise that seed is. Nothing else enters.")
KIND = "the mean of the probabilities of several weights (the ensemble)"
ENSEMBLE = "the ensemble"


def mean_probabilities(logits: list[torch.Tensor]) -> torch.Tensor:
    """The ensemble's probabilities: the mean over the seeds of each seed's softmax, in double
    precision. `logits` holds one (exams, 4) tensor per seed, the exams in the same order."""
    return torch.stack([F.softmax(values.double(), dim=1) for values in logits]).mean(dim=0)


def cross_entropy_of(probabilities: torch.Tensor, labels: torch.Tensor) -> float:
    """The mean over exams of minus the log of the probability of the reference category. The
    same function gives each seed's value (one seed) and the ensemble's. A
    reference category whose probability is 0 stops it; nothing is clipped."""
    picked = probabilities[torch.arange(len(labels)), labels.long()]
    if bool((picked <= 0).any()):
        raise RunStopped("A reference category has probability 0, so the cross-entropy has no "
                         "finite value. Nothing is clipped; the "
                         "comparison stops. Check the inputs. No record was written.")
    return float(-torch.log(picked).mean())


def _label(record: dict) -> str:
    return f"{record['training setting']['name']}, seed {record['seed']}"


def released_words(ensemble: bool, n_seeds: int, seed) -> str:
    """The answer: which model is released."""
    if ensemble:
        return f"released: the mean of {NUMBER_WORDS.get(n_seeds, n_seeds)} seeds"
    return f"released: seed {seed}"


def check_members(checksums: list[str], members) -> None:
    """Stop unless the weights are exactly the members named. `members` holds the
    first characters of each member's checksum; None skips the check (tests only)."""
    if members is None:
        return
    matched = [next((m for m in members if c.startswith(m)), None) for c in checksums]
    if None in matched or sorted(matched) != sorted(members):
        found = ", ".join(c[:16] for c in checksums)
        raise RunStopped(
            "The weights given are not the seeds the ensemble names (the three seeds of "
            f"`all` at the fixed rate: {', '.join(members)}). Found: {found}. One ensemble only "
            "; the command stops. No record was written.")


def validate(manifest: Manifest, input_setting, run_dirs: list, output_dir, *,
             manifest_sha256: str, device: str = "cpu", exams_per_forward: int = 4,
             workers: int = 0, members=RELEASE_MEMBERS) -> dict:
    """The ensemble's validation comparison. See the module's text."""
    output_dir = Path(output_dir)
    if (output_dir / EXPORT / VALIDATION_RECORD).exists():
        raise FileExistsError("The output folder already holds a record. Give a new folder.")
    if len(run_dirs) < 2:
        raise RunStopped("An ensemble needs two seeds or more.")
    runs = [(Path(d), _read_run(Path(d), manifest_sha256, input_setting)) for d in run_dirs]
    records = [record for _, record in runs]
    if len({record["chosen weights"]["file sha256"] for record in records}) != len(records):
        raise RunStopped("The same weights are given twice.")
    # _read_run has checked each best.pt against the checksum its record names.
    check_members([record["chosen weights"]["file sha256"] for record in records], members)
    if len({record["variant"] for record in records}) != 1:
        raise RunStopped("The seeds of an ensemble are of one variant.")
    exams_used = {record["training setting"]["exams_used"] for record in records}
    if len(exams_used) != 1:
        raise RunStopped("The seeds of an ensemble use the same exams.")
    validation, _ = _exams_of_set(manifest, "validation", exams_used.pop())

    logits_by_seed, labels, failed_first = [], None, None
    members = []
    for run_dir, record in runs:
        model = load_pretrained_cnn(device, run_dir / SERVER_ONLY / "best.pt")
        logits, found_labels, failed = evaluate(model, validation, input_setting,
                                                torch.device(device), exams_per_forward, workers)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        if labels is None:
            labels, failed_first = found_labels, set(failed)
        elif set(failed) != failed_first or not torch.equal(found_labels, labels):
            raise RunStopped("The seeds did not score the same validation exams.")
        logits_by_seed.append(logits)
        # The same function as the ensemble's value, on one seed.
        recomputed = (cross_entropy_of(mean_probabilities([logits]), found_labels)
                      if len(found_labels) else None)
        recorded = _recorded_cross_entropy(record)
        agrees = (recomputed is not None and recorded is not None
                  and math.isclose(recomputed, recorded, abs_tol=AGREES_WITHIN))
        members.append({"record": record, "recomputed": recomputed, "recorded": recorded,
                        "agrees": agrees})
    if not len(labels):
        raise RunStopped("No validation exam could be scored.")
    differ = [_label(m["record"]) for m in members if not m["agrees"]]
    if differ:
        raise RunStopped(
            "The validation cross-entropy recomputed from best.pt does not agree with the run "
            f"record within {AGREES_WITHIN} for: " + "; ".join(differ) + ". The comparison "
            "stops; check the inputs. No record was written.")

    ensemble_value = cross_entropy_of(mean_probabilities(logits_by_seed), labels)
    chosen = min(members, key=lambda m: m["recorded"])
    released = released_words(ensemble_value < chosen["recomputed"], len(members),
                              chosen["record"]["seed"])
    checksums = [m["record"]["chosen weights"]["file sha256"] for m in members]
    record = {
        "stage": "ensemble validation",
        "written (UTC)": now(),
        "code": code_version(),
        "environment": environment(device),
        "limitation": input_setting.limitation_line,
        "manifest": {"file sha256": manifest_sha256},
        "input setting": {"name": input_setting.name, "file sha256": input_setting.file_sha256},
        "rule": RULE,
        "validation exams scored": int(len(labels)),
        "seeds": [{
            "training setting": m["record"]["training setting"]["name"],
            "seed": m["record"]["seed"],
            "chosen epoch": m["record"]["chosen epoch"],
            "chosen weights, file sha256": m["record"]["chosen weights"]["file sha256"],
            "validation cross-entropy, recomputed here": round(m["recomputed"], 4),
            "validation cross-entropy at the chosen epoch, as the run record gives it":
                round(m["recorded"], 4),
            f"the two agree within {AGREES_WITHIN}": "agrees",
        } for m in members],
        ENSEMBLE: {
            "weights, combined sha256 (the reading and the decision record use it)":
                combined_sha256(checksums),
            "validation cross-entropy": round(ensemble_value, 4),
            "validation cross-entropy, full value": ensemble_value,
        },
        "the selected seed (lowest validation cross-entropy in its record)": {
            "seed": _label(chosen["record"]),
            "validation cross-entropy, recomputed here": round(chosen["recomputed"], 4),
            "validation cross-entropy, recomputed here, full value": chosen["recomputed"],
        },
        "the released model": released,
    }
    (output_dir / EXPORT).mkdir(parents=True, exist_ok=True)
    with open(output_dir / EXPORT / VALIDATION_RECORD, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return record


def _read_inference(run_dir: Path) -> tuple[dict, list[dict], list[list[str]]]:
    try:
        with open(run_dir / EXPORT / "run_record.json", encoding="utf-8") as handle:
            record = json.load(handle)
        with open(run_dir / SERVER_ONLY / "predictions.csv", newline="",
                  encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        with open(run_dir / SERVER_ONLY / "not_scored.csv", newline="",
                  encoding="utf-8") as handle:
            not_scored = sorted(csv.reader(handle))
    except (OSError, ValueError):
        raise RunStopped("A run folder given holds no readable inference run.") from None
    if record.get("stage") != "inference" or record.get("complete") is not True:
        raise RunStopped("A run folder given does not hold a finished inference run.")
    return record, rows, not_scored


def combine(run_dirs: list, output_dir, *, members=RELEASE_MEMBERS) -> dict:
    """Write the ensemble's outputs in the form of an inference run."""
    output_dir = Path(output_dir)
    if (output_dir / SERVER_ONLY).exists() or (output_dir / EXPORT).exists():
        raise FileExistsError("The output folder already holds a run. Give a new folder.")
    if len(run_dirs) < 2:
        raise RunStopped("An ensemble needs two seeds or more.")
    found = [_read_inference(Path(d)) for d in run_dirs]
    records = [record for record, _, _ in found]
    checksums = [record["weights"]["file sha256"] for record in records]
    if len(set(checksums)) != len(checksums):
        raise RunStopped("The same weights are given twice.")
    check_members(checksums, members)
    if any(record["weights"].get("kind") == "pretrained (upstream)" for record in records):
        raise RunStopped("Each run of an ensemble is scored with a fine-tuned model's weights.")
    for entry in ("input setting", "manifest", "sets scored", "limitation"):
        if len({json.dumps(record.get(entry), sort_keys=True) for record in records}) != 1:
            raise RunStopped(f"The runs of an ensemble differ in their {entry}.")
    first_rows, first_not_scored = found[0][1], found[0][2]
    keyed = []
    for _, rows, not_scored in found:
        if not_scored != first_not_scored:
            raise RunStopped("The runs of an ensemble did not leave out the same exams.")
        by_key = {row["exam_key"]: row for row in rows}
        if len(by_key) != len(rows) or set(by_key) != {row["exam_key"] for row in first_rows}:
            raise RunStopped("The runs of an ensemble did not score the same exams.")
        keyed.append(by_key)
    same = [column for column in PREDICTION_COLUMNS if not column.startswith("p_")]

    (output_dir / SERVER_ONLY).mkdir(parents=True)
    (output_dir / EXPORT).mkdir(parents=True)
    with open(output_dir / SERVER_ONLY / "predictions.csv", "w", newline="",
              encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PREDICTION_COLUMNS)
        for row in first_rows:
            key = row["exam_key"]
            if any(by_key[key][column] != row[column] for by_key in keyed for column in same):
                raise RunStopped("The runs of an ensemble differ about an exam they scored.")
            mean = np.mean([[float(by_key[key][f"p_{letter}"]) for letter in DENSITY_LETTERS]
                            for by_key in keyed], axis=0)
            writer.writerow([row[column] if not column.startswith("p_")
                             else f"{mean[DENSITY_LETTERS.index(column[2:])]:.8f}"
                             for column in PREDICTION_COLUMNS])
    with open(output_dir / SERVER_ONLY / "not_scored.csv", "w", newline="",
              encoding="utf-8") as handle:
        csv.writer(handle).writerows(
            [["exam_key", "reason"]] + [row for row in first_not_scored if row[0] != "exam_key"])

    record = {
        "stage": "inference",
        "kind": KIND,
        "started (UTC)": now(),
        "complete": True,
        "limitation": records[0].get("limitation"),
        "code": code_version(),
        "input setting": records[0]["input setting"],
        "weights": {
            "kind": KIND,
            "file sha256": combined_sha256(checksums),
            "how the checksum is made": "SHA-256 of the seeds' weight checksums, sorted, one to "
                                        "a line",
            "seeds' weights, file sha256": checksums,
        },
        "manifest": records[0]["manifest"],
        "sets scored": records[0].get("sets scored"),
        "code commits of the seeds' inference runs": sorted(
            {record["code"]["commit"] for record in records}),
        "counts (exams)": {"scored": len(first_rows)},
        "finished (UTC)": now(),
    }
    with open(output_dir / EXPORT / "run_record.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="the validation comparison")
    check.add_argument("--manifest", required=True, help="the manifest the runs trained from")
    check.add_argument("--input-setting", required=True, help="the input setting the runs used")
    check.add_argument("--run", dest="runs", action="append", required=True,
                       help="a finished training run's folder, one for each seed")
    check.add_argument("--output-dir", required=True, help="a new folder for the record")
    check.add_argument("--image-root", default=None,
                       help="the folder image paths in the manifest are relative to")
    check.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                       help="cpu, cuda, or cuda:N")
    check.add_argument("--exams-per-forward", type=int, default=4,
                       help="exams in one forward pass (default 4)")
    check.add_argument("--workers", type=int, default=0,
                       help="processes that read images (default 0: the main process)")
    join = commands.add_parser("combine", help="the ensemble's outputs from the seeds' inference "
                                               "runs, as one inference run")
    join.add_argument("--run", dest="runs", action="append", required=True,
                      help="an inference run folder of one seed (step 8b)")
    join.add_argument("--output-dir", required=True, help="a new folder for the ensemble's run")
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            manifest = read_manifest(args.manifest, image_root=args.image_root)
            record = validate(manifest, load_input_setting(args.input_setting), args.runs,
                              args.output_dir, manifest_sha256=sha256_of(args.manifest),
                              device=args.device, exams_per_forward=args.exams_per_forward,
                              workers=args.workers)
        else:
            record = combine(args.runs, args.output_dir)
    except (RunStopped, ConfigError, FileExistsError) as problem:
        raise SystemExit(str(problem)) from None
    print(json.dumps(record, indent=2))
    if args.command == "validate":
        # The comparison and its answer, last.
        chosen = record["the selected seed (lowest validation cross-entropy in its record)"]
        print(f"\nthe ensemble: {record[ENSEMBLE]['validation cross-entropy, full value']!r}"
              f"\n{chosen['seed']}, recomputed here: "
              f"{chosen['validation cross-entropy, recomputed here, full value']!r}"
              f"\n{record['the released model']}")


if __name__ == "__main__":
    main()
