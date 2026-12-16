"""Find candidate example cases for the report, by a fixed and random procedure.

    python -m density_finetune.examples --manifest PATH --pairs DIR --seed N --per-kind N
                                        --model pretrained RUN [RUN ...]
                                        --model VARIANT:SEED RUN [RUN ...]
                                        --output-dir DIR [--image-root DIR]
                                        [--exclude-column COLUMN ...]
                                        [--keep-women-with-more-than-two-runs] [--min-cell N]

There are four kinds of case:

  1. agreement: an implant exam where the predicted category equals the radiologist's;
  2. disagreement: an implant exam where they differ by two categories or more;
  3. a paired woman whose predicted category changes between her no-implant and implant exams;
  4. a paired woman whose predicted category stays the same.

Kinds 1 and 2 are listed for every model given; kinds 3 and 4 for the pretrained model only.
For each kind, every eligible exam or woman is listed in a random order drawn from a seed written
down beforehand. The candidates are then looked at on the data machine (the review notebook is
not part of this repository), and the first one in the order with no identifying marks is used.

Who can be drawn:

  - kinds 1 and 2: validation implant exams; only if a model has none of a kind, the paired
    women's implant exams, under the rule below;
  - kinds 3 and 4: paired women, except those whose pair was on two scales, whose pair differs
    in the prior breast cancer flag, who carry a date mark or a mark in an `--exclude-column`
    column, who have more than two runs (unless `--keep-women-with-more-than-two-runs`), or who
    fall in a cell of fewer than `--min-cell` women in a model's table of predicted categories;
  - development women are never drawn: they have no implant exam.

The full list goes to `stays_on_data_machine/candidates.csv` (identifiers, image paths,
categories), which stays on the data machine. The command prints and exports only the seed, the
number of cases per kind, and the number of candidates of each kind. It opens no image.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .config import sha256_of
from .images import VIEWS
from .manifest import DENSITY_LETTERS, Exam, Manifest, ManifestError, mask, read_manifest
from .outputs import ModelOutputs, read_model_outputs
from .pairing import DIFFERENT
from .pairs import read_marked_women
from .reading import PRETRAINED, read_pairs
from .runrecord import RunStopped, code_version, now

SERVER_ONLY = "stays_on_data_machine"
EXPORT = "export"
RECORD = "examples_record.json"
CANDIDATES = "candidates.csv"

KINDS = {
    1: "agreement: predicted category equals the radiologist's (implant exam)",
    2: "disagreement: predicted category two or more from the radiologist's (implant exam)",
    3: "paired woman: predicted category differs between her two exams",
    4: "paired woman: the same predicted category at her two exams",
}
VALIDATION_WOMEN, PAIRED_WOMEN = "validation women", "paired (test) women"

EXAM_COLUMNS = ("key", "implant", "predicted", "reference", *VIEWS)
CANDIDATE_COLUMNS = ("kind", "kind_in_words", "model", "drawn_from", "order", "woman_key",
                     *(f"exam_1_{c}" for c in EXAM_COLUMNS),
                     *(f"exam_2_{c}" for c in EXAM_COLUMNS))


def _letter(category: int | None) -> str:
    """A category from 1 to 4 as its letter."""
    return "" if category is None else DENSITY_LETTERS[category - 1]


def _exam_fields(exam: Exam, outputs: ModelOutputs) -> list:
    reference = None if exam.density_reference is None else exam.density_reference + 1
    return [exam.exam_key, int(exam.implant), _letter(outputs.exams[exam.exam_key].predicted),
            _letter(reference), *(str(exam.image_paths[view]) for view in VIEWS)]


def _in_order(items: list, seed: int, kind: int, model_position: int) -> list:
    """The items in a random order drawn from the recorded seed. Each list (kind and model) has
    its own stream, so adding a model does not change the order of another's list."""
    items = sorted(items, key=lambda item: item[0])
    rng = np.random.default_rng([seed, kind, model_position])
    return [items[i] for i in rng.permutation(len(items))]


def _kind_of_single(predicted: int, reference: int) -> int | None:
    if predicted == reference:
        return 1
    if abs(predicted - reference) >= 2:
        return 2
    return None


def eligible_paired_women(rows, models: list[ModelOutputs], excluded_by_column: set[str],
                          keep_more_runs: bool, min_cell: int) -> dict:
    """The paired women who may be drawn: woman -> (implant exam key, no-implant exam key)."""
    pairs = {}
    for row in rows:
        if row.first is None:
            continue
        on_two_scales = row.moved or not row.in_primary
        if (on_two_scales or row.cancer_flag_first == DIFFERENT or row.marked
                or row.woman_key in excluded_by_column
                or (row.n_runs > 2 and not keep_more_runs)):
            continue
        pairs[row.woman_key] = row.first
    # A woman in a cell of 1 to min_cell - 1 of any model's table of predicted categories (at
    # her implant exam, at her no-implant exam) is not drawn. The table is over all women with
    # a pair and both outputs, as the reading gives it.
    small = set()
    for outputs in models:
        cells: dict[tuple, list[str]] = {}
        for row in rows:
            if row.first is None or not all(key in outputs.exams for key in row.first):
                continue
            implant, no_implant = row.first
            cell = (outputs.exams[implant].predicted, outputs.exams[no_implant].predicted)
            cells.setdefault(cell, []).append(row.woman_key)
        for women in cells.values():
            if 0 < len(women) < min_cell:
                small.update(women)
    return {woman: pair for woman, pair in pairs.items() if woman not in small}


def search(manifest: Manifest, rows, models: dict[str, ModelOutputs], *, seed: int,
           excluded_by_column: set[str], keep_more_runs: bool = False,
           min_cell: int = 5) -> tuple[list[list], dict]:
    """The candidate rows, in order, and the counts for the record."""
    if PRETRAINED not in models:
        raise RunStopped("The pretrained model must be given: kinds 3 and 4 use it.")
    exams = {exam.exam_key: exam for exam in manifest.all_exams}
    missing = [key for row in rows if row.first for key in row.first if key not in exams]
    if missing:
        raise RunStopped("The pairs file names exams that are not in this manifest. Give a "
                         "manifest that holds the paired women.")
    paired = eligible_paired_women(rows, list(models.values()), excluded_by_column,
                                   keep_more_runs, min_cell)
    order = list(models)
    candidates: list[list] = []
    counts: dict = {}

    def add(kind: int, name: str, drawn_from: str, items: list) -> None:
        listed = _in_order(items, seed, kind, order.index(name))
        for n, (_, woman, fields) in enumerate(listed, start=1):
            candidates.append([kind, KINDS[kind], name, drawn_from, n, woman, *fields])
        counts.setdefault(f"kind {kind}", {})[name] = {
            "drawn from": drawn_from, "candidates": mask(len(listed), min_cell)}

    for name, outputs in models.items():
        found: dict[int, list] = {1: [], 2: []}
        for exam in exams.values():
            if (exam.set == "validation" and exam.implant and exam.density_reference is not None
                    and exam.exam_key in outputs.exams):
                kind = _kind_of_single(outputs.exams[exam.exam_key].predicted,
                                       exam.density_reference + 1)
                if kind:
                    found[kind].append((exam.exam_key, exam.woman_key,
                                        _exam_fields(exam, outputs) + [""] * len(EXAM_COLUMNS)))
        for kind in (1, 2):
            if found[kind]:
                add(kind, name, VALIDATION_WOMEN, found[kind])
                continue
            fallback = []
            for woman, (implant, _) in paired.items():
                exam = exams[implant]
                if exam.density_reference is None or implant not in outputs.exams:
                    continue
                if _kind_of_single(outputs.exams[implant].predicted,
                                   exam.density_reference + 1) == kind:
                    fallback.append((implant, woman,
                                     _exam_fields(exam, outputs) + [""] * len(EXAM_COLUMNS)))
            add(kind, name, PAIRED_WOMEN, fallback)

    pretrained = models[PRETRAINED]
    found = {3: [], 4: []}
    for woman, (implant, no_implant) in paired.items():
        if implant not in pretrained.exams or no_implant not in pretrained.exams:
            continue
        same = pretrained.exams[implant].predicted == pretrained.exams[no_implant].predicted
        found[4 if same else 3].append(
            (woman, woman, _exam_fields(exams[implant], pretrained)
             + _exam_fields(exams[no_implant], pretrained)))
    for kind in (3, 4):
        add(kind, PRETRAINED, PAIRED_WOMEN, found[kind])
    return candidates, counts


def write_examples(manifest: Manifest, pairs_dir, model_runs: dict, output_dir, *, seed: int,
                   per_kind: int, excluded_by_column: set[str], exclude_columns: list[str],
                   keep_more_runs: bool = False, min_cell: int = 5,
                   manifest_sha256: str | None = None) -> dict:
    output_dir = Path(output_dir)
    if (output_dir / EXPORT / RECORD).exists():
        raise FileExistsError("The output folder already holds a search. Give a new folder.")
    if per_kind < 1:
        raise RunStopped("--per-kind must be 1 or more, the same for every kind.")
    rows, _, pairs_sha256 = read_pairs(pairs_dir)
    models = {name: read_model_outputs(name, runs) for name, runs in model_runs.items()}
    for name in models:
        if name != PRETRAINED and ":" not in name:
            raise RunStopped("A fine-tuned model is named VARIANT:SEED.")
    candidates, counts = search(manifest, rows, models, seed=seed,
                                excluded_by_column=excluded_by_column,
                                keep_more_runs=keep_more_runs, min_cell=min_cell)
    (output_dir / SERVER_ONLY).mkdir(parents=True, exist_ok=True)
    (output_dir / EXPORT).mkdir(parents=True, exist_ok=True)
    with open(output_dir / SERVER_ONLY / CANDIDATES, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CANDIDATE_COLUMNS)
        writer.writerows(candidates)
    record = {
        "stage": "examples",
        "written (UTC)": now(),
        "code": code_version(),
        "rules": "fixed before the search (docs/examples.md)",
        "seed (from the decision log)": seed,
        "cases per kind, set before the search": per_kind,
        "kinds": {f"kind {k}": words for k, words in KINDS.items()},
        "candidates of each kind, by model": counts,
        "women left out of kinds 3 and 4 and of the fallback": {
            "pairs on two scales": True, "pairs with a change in the prior breast cancer flag":
            True, "women with a date mark": True,
            "women with more than two runs": not keep_more_runs,
            "women marked in the manifest columns": exclude_columns,
            f"women in a cell of fewer than {min_cell} of a table of predicted categories": True},
        "pairs file, sha256": pairs_sha256,
        "manifest, sha256": manifest_sha256,
        "models": {name: {"weights sha256": outputs.weights_sha256}
                   for name, outputs in models.items()},
        "candidates file": f"{SERVER_ONLY}/{CANDIDATES} (keys and paths; it never leaves the "
                           "server)",
    }
    with open(output_dir / EXPORT / RECORD, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True,
                        help="a manifest holding the validation women and the paired women")
    parser.add_argument("--pairs", required=True, help="the folder the pairs command wrote")
    parser.add_argument("--seed", type=int, required=True,
                        help="the seed written in the decision log before the search")
    parser.add_argument("--per-kind", type=int, required=True,
                        help="cases to be shown of each kind, the same for all")
    parser.add_argument("--model", dest="models", action="append", nargs="+", required=True,
                        metavar=("NAME", "RUN"),
                        help="pretrained, or VARIANT:SEED, and its inference run folders")
    parser.add_argument("--output-dir", required=True, help="a new folder for the search")
    parser.add_argument("--image-root", default=None,
                        help="the folder image paths in the manifest are relative to")
    parser.add_argument("--exclude-column", dest="exclude_columns", action="append", default=[],
                        metavar="COLUMN",
                        help="a manifest column whose marked women are not drawn; may be given "
                             "more than once (for example implant_one_side)")
    parser.add_argument("--keep-women-with-more-than-two-runs", action="store_true",
                        help="only if that group's count is given as a number in the products")
    parser.add_argument("--min-cell", type=int, default=5,
                        help="counts from 1 to N-1 are replaced by 'fewer than N' (default 5)")
    args = parser.parse_args(argv)
    try:
        manifest = read_manifest(args.manifest, image_root=args.image_root)
        excluded = set()
        for column in args.exclude_columns:
            excluded |= read_marked_women(args.manifest, column)
        record = write_examples(
            manifest, args.pairs, {spec[0]: spec[1:] for spec in args.models}, args.output_dir,
            seed=args.seed, per_kind=args.per_kind, excluded_by_column=excluded,
            exclude_columns=args.exclude_columns,
            keep_more_runs=args.keep_women_with_more_than_two_runs, min_cell=args.min_cell,
            manifest_sha256=sha256_of(args.manifest))
    except (RunStopped, ManifestError, FileExistsError) as problem:
        raise SystemExit(str(problem)) from None
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
