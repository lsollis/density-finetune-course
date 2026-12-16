"""The yardstick: how much the model's score moves between two exams of the same woman when
her implant status does not change.

    python -m density_finetune.yardstick --manifest PATH --run DIR [--run DIR ...]
                                         --output-dir DIR [--set NAME ...]
                                         [--group-column COLUMN [--group VALUE ...]]
                                         [--spacing-column COLUMN] [--min-cell N]

It reads inference outputs for women outside the test set (by default the `development` set;
`--set` chooses others). For each woman it takes every pair of consecutive exams with the same
implant status that were both scored, and computes the later score minus the earlier, and that
change per year. Each woman contributes one value, the mean over her pairs. The results are
given for all such pairs, for pairs from the same unit model, and for pairs from different unit
models, by group and implant status: numbers of women and pairs, and the median, quartiles,
mean, and standard deviation of the change and of its size. A woman's group is her set, or her
value in the column given with `--group-column`.

The precision floor is written at the top of the record. Each woman contributes her earliest
such pair; the standard deviation of that change is taken within each group and pooled. The
interval of the implant effect cannot be narrower than about 0.2 times this number, so it says
what size of effect the design could detect. It is written down before the test women are
scored.

The record also holds the one-category check: over the no-implant exams read, the number in each
predicted category, whether any one category holds 90% or more, and the agreement with the
radiologist. If one category does, the model is not usable on these images: the command says so,
writes no record, and stops. That stop applies to the pretrained model; for a model named with
`--model-name` the result is recorded and nothing stops.

It never reads the outputs of a test woman or of a woman with both implant statuses, and stops
if asked to. The output, `export/yardstick_record.json`, holds no identifier, no path, and no
single exam's output. Measures and their counts are exact, to four places. Results are only
split by group and implant status where every part holds at least `--min-cell` women.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import sha256_of
from .estimates import DRAWS, NOT_ENOUGH, agreement_estimates, tables_by_woman
from .manifest import Manifest, ManifestError, quantiles, read_manifest
from .outputs import EXPORT, ModelOutputs, check_against_manifest, read_model_outputs
from .pairing import DIFFERENT, paired_woman_keys, same_scale
from .runrecord import RunStopped, code_version, now

ALL_PAIRS, SAME_UNIT, DIFFERENT_UNITS, UNIT_NOT_KNOWN = (
    "all pairs", "pairs from the same model of unit", "pairs from different models of unit",
    "pairs with a model of unit that is not known")
UNIT_LINES = (ALL_PAIRS, SAME_UNIT, DIFFERENT_UNITS, UNIT_NOT_KNOWN)
#: The precision floor: the half-width of the interval of the shift is at least about this share of the
#: standard deviation of the yardstick's changes.
FLOOR_SHARE = 0.2
PRETRAINED = "pretrained"
#: Check 5 of the input setting: with this share or more of the exams in
#: one predicted category, the setting is not accepted.
ONE_CATEGORY_SHARE = 0.90
CHECK_5 = "the one-category check"
CATEGORY_CELLS = "exams by predicted category"
ONE_CATEGORY = ("one predicted category holds 90% or more of the exams (the setting is then "
                "not accepted)")


def _summary(values: list[float], digits: int = 4) -> dict:
    """Median, quartiles, mean, and standard deviation of one value per woman: model outputs,
    printed exactly."""
    array = np.asarray(values, dtype=float)
    return {**quantiles(values, ("median", "lower quartile", "upper quartile"), 0,
                        digits=digits, unit="women"),
            "mean": round(float(array.mean()), digits),
            "standard deviation": (round(float(array.std(ddof=1)), digits)
                                   if len(array) > 1 else None)}


def _line(per_woman: dict[str, list[float]], per_woman_per_year: dict[str, list[float]],
          pairs: int, min_cell: int) -> dict:
    """One line of the yardstick from each woman's changes (and changes per year). Its counts
    are exact; its summaries are not estimated on fewer than `min_cell` women."""
    changes = [float(np.mean(values)) for values in per_woman.values()]
    per_year = [float(np.mean(values)) for values in per_woman_per_year.values()]
    floor = max(min_cell, 2)
    line: dict = {"women": len(changes), "pairs of exams": pairs}
    if len(changes) < floor:
        line["change in score"] = NOT_ENOUGH.format(n=floor)
        return line
    line["change in score, later exam minus earlier (one value per woman)"] = _summary(changes)
    line["size of the change in score"] = _summary([abs(value) for value in changes])
    deviation = float(np.std(changes, ddof=1))
    line["floor for the half-width of the interval of the shift (0.2 times the standard "
         "deviation)"] = round(FLOOR_SHARE * deviation, 4)
    line["women with the years between the exams"] = len(per_year)
    if len(per_year) >= floor:
        line["change in score per year (one value per woman)"] = _summary(per_year)
    return line


LARGEST_SHARE = "largest share of the exams in one predicted category"
CATEGORY_DIFFERS = ("share of women whose predicted category differs between her earliest two "
                    "neighbouring exams, by group (added after the first reading)")


def development_check(exams: list, outputs: ModelOutputs, min_cell: int = 5,
                      draws: int = DRAWS, seed: int = 0) -> dict:
    """Check 5 of the input setting, on the no-implant exams of the women the yardstick reads.

    The spread of predicted categories, and the agreement with the reference with its interval
    by woman. `exams` are exams of women outside the test set who have no implant exam.

    Model performance, printed exactly: the exams by predicted category,
    the largest share to four places, and the agreement. `min_cell` is the floor below which the
    agreement is not estimated.
    """
    listed = [exam for exam in exams if not exam.implant]
    scored = [exam for exam in listed if exam.exam_key in outputs.exams]
    if not scored:
        return {"no-implant exams with an output": 0, ONE_CATEGORY: None}
    letters = "abcd"
    predicted = [outputs.exams[exam.exam_key].predicted for exam in scored]
    counts = {letters[c - 1]: predicted.count(c) for c in range(1, 5)}
    top = max(counts, key=counts.get)
    largest = counts[top] / len(scored)
    with_reference = [exam for exam in scored if exam.density_reference is not None]
    women = sorted({exam.woman_key for exam in with_reference})
    index = {woman: n for n, woman in enumerate(women)}
    agreement = "not given: no exam with a reference" if not women else agreement_estimates(
        tables_by_woman([index[exam.woman_key] for exam in with_reference],
                        [exam.density_reference + 1 for exam in with_reference],
                        [outputs.exams[exam.exam_key].predicted for exam in with_reference],
                        len(women)),
        draws=draws, seed=seed, min_women=min_cell)
    return {
        "no-implant exams listed": len(listed),
        "no-implant exams with an output": len(scored),
        CATEGORY_CELLS: counts,
        LARGEST_SHARE: round(largest, 4),
        ONE_CATEGORY: largest >= ONE_CATEGORY_SHARE,
        "agreement with the radiologist's call, intervals by woman": agreement,
        "what it is for": "a check that the pipeline works on this data set. These women are "
                          "not a random sample of women without implants, so it does not "
                          "estimate how well the model performs",
    }


def read_groups(manifest_path: str | Path, column: str) -> dict[str, str]:
    """Each woman's value in one column of the manifest (the value of her first row)."""
    with open(manifest_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if column not in (reader.fieldnames or []):
            raise RunStopped(f"The manifest has no column named {column}.")
        groups: dict[str, str] = {}
        for row in reader:
            groups.setdefault(row["woman_key"].strip(), (row[column] or "").strip() or "blank")
    return groups


def yardstick(manifest: Manifest, outputs: ModelOutputs, sets: list[str],
              min_cell: int = 5, groups: dict[str, str] | None = None,
              only_groups: list[str] | None = None) -> dict:
    """The yardstick for the women of the named sets. Counts and summaries only.

    `groups` gives each woman's group (see `read_groups`); without it her set is her group.
    `only_groups` keeps the women of those groups.
    """
    if "test" in sets:
        raise RunStopped("The yardstick is never taken from the test set.")
    if not manifest.has_exam_order:
        raise RunStopped("The manifest has no `exam_order` column.")
    paired = paired_woman_keys(manifest)
    by_woman = defaultdict(list)
    group_of: dict[str, str] = {}
    for exam in manifest.all_exams:
        if exam.set not in sets:
            continue
        group = groups.get(exam.woman_key, "blank") if groups is not None else f"set {exam.set}"
        if only_groups is not None and group not in only_groups:
            continue
        group_of[exam.woman_key] = group if groups is None else f"group {group}"
        by_woman[exam.woman_key].append(exam)
    n_paired = sum(1 for woman in by_woman if woman in paired)
    if n_paired:
        raise RunStopped(f"{n_paired} woman (women) of the named sets have exams of both "
                         "implant statuses. The yardstick does not read their outputs.")

    # (set, implant status, unit line) -> woman -> her changes
    changes: dict = defaultdict(lambda: defaultdict(list))
    per_year: dict = defaultdict(lambda: defaultdict(list))
    n_pairs: dict = defaultdict(int)
    possible: dict = defaultdict(int)       # (group, implant status) -> pairs the listing allows
    two_scales: dict = defaultdict(int)
    earliest: dict[str, list[float]] = defaultdict(list)   # group -> one change per woman
    moved: dict[str, int] = defaultdict(int)   # group -> women whose category differs there
    for woman, exams in by_woman.items():
        exams = sorted(exams, key=lambda exam: exam.exam_order)
        first_pair = True
        for earlier, later in zip(exams, exams[1:]):
            if (later.exam_order != earlier.exam_order + 1
                    or later.implant != earlier.implant):
                continue
            possible[(group_of[woman], earlier.implant_status)] += 1
            if (earlier.exam_key not in outputs.exams
                    or later.exam_key not in outputs.exams):
                continue
            change = outputs.exams[later.exam_key].score - outputs.exams[earlier.exam_key].score
            if first_pair:
                earliest[group_of[woman]].append(change)
                moved[group_of[woman]] += (outputs.exams[later.exam_key].predicted
                                           != outputs.exams[earlier.exam_key].predicted)
                first_pair = False
            unit = (UNIT_NOT_KNOWN if earlier.unit_model is None or later.unit_model is None
                    else SAME_UNIT if earlier.unit_model == later.unit_model else DIFFERENT_UNITS)
            years = None
            if earlier.years_from_first_exam is not None and later.years_from_first_exam is not None:
                years = later.years_from_first_exam - earlier.years_from_first_exam
            for line in (ALL_PAIRS, unit):
                key = (group_of[woman], earlier.implant_status, line)
                changes[key][woman].append(change)
                n_pairs[key] += 1
                if years is not None and years > 0:
                    per_year[key][woman].append(change / years)
                two_scales[key] += same_scale(
                    earlier.detector_spacing, later.detector_spacing) == DIFFERENT

    # Group and implant status describe the women, so the table is
    # cut by them only where every cut it makes holds `min_cell` women or more.
    women_of_group = Counter(group_of.values())
    women_of_cell = Counter((group_of[woman], exams[0].implant_status)
                            for woman, exams in by_woman.items())
    if len(women_of_cell) > 1 and any(n < min_cell for n in women_of_cell.values()):
        raise RunStopped(
            f"A group or implant status of the women read holds fewer than {min_cell} women, so "
            "the yardstick is not cut by them. Keep only groups "
            f"of {min_cell} women or more (--group, --set), or read one group.")
    table: dict = {}
    for (group, status) in sorted({key[:2] for key in changes}):
        for line in UNIT_LINES:
            key = (group, status, line)
            if key not in changes:
                continue
            cell = _line(changes[key], per_year[key], n_pairs[key], min_cell)
            if line == ALL_PAIRS:
                cell["pairs the listing allows"] = possible[(group, status)]
            cell["of the pairs, on two scales (spacings more than 2% apart)"] = two_scales[key]
            table.setdefault(group, {}).setdefault(f"{status} at both exams", {})[line] = cell

    # The precision floor: one pair per woman, each group apart, variances averaged.
    enough = {group: values for group, values in sorted(earliest.items())
              if len(values) >= max(min_cell, 2)}
    deviations = {group: float(np.std(values, ddof=1)) for group, values in enough.items()}
    number = (float(np.sqrt(np.mean([d ** 2 for d in deviations.values()])))
              if deviations else None)
    # Added after the first reading (asked for after the first results): how often
    # the predicted category differs between two neighbouring exams with no implant change.
    # A share with its count and total.
    category_differs = {}
    for group, values in sorted(earliest.items()):
        category_differs[group] = (
            NOT_ENOUGH.format(n=min_cell) if len(values) < max(min_cell, 1)
            else {"share": round(moved[group] / len(values), 4), "women": moved[group],
                  "of women": len(values)})
    return {
        CATEGORY_DIFFERS: category_differs,
        "the precision floor": {
            "value": None if number is None else round(number, 4),
            "floor for the half-width of the interval of the shift (0.2 times the value)":
                None if number is None else round(FLOOR_SHARE * number, 4),
            "it is": (
                "not given: no group has enough women" if number is None
                else f"the standard deviation of {next(iter(deviations))} alone"
                if len(deviations) == 1
                else "the square root of the mean of the variances of " + ", ".join(deviations)),
            "one pair per woman": "her earliest pair of adjacent exams with the same implant "
                                  "status and an output each, whatever the units; the change "
                                  "in score, later exam minus earlier",
            "women, by group": {group: len(values) for group, values in sorted(earliest.items())},
            "standard deviation of the change, by group": {
                group: round(d, 4) for group, d in deviations.items()},
        },
        "sets read": list(sets),
        "groups": ("each woman's set" if groups is None else
                   "each woman's value in the manifest column named with --group-column"),
        "groups kept": "all" if only_groups is None else list(only_groups),
        "women read": len(by_woman),
        "women read, by group": dict(sorted(women_of_group.items())),
        CHECK_5: development_check(
            [exam for exams in by_woman.values() for exam in exams], outputs, min_cell),
        "a pair is": "two exams of one woman with consecutive `exam_order` numbers, the same "
                     "implant status, and an output each",
        "by group, implant status, and unit": table,
    }


def write_yardstick(manifest: Manifest, outputs: ModelOutputs, sets: list[str],
                    output_dir: str | Path, *, min_cell: int = 5,
                    manifest_sha256: str | None = None, groups: dict[str, str] | None = None,
                    only_groups: list[str] | None = None) -> dict:
    output_dir = Path(output_dir)
    if (output_dir / EXPORT).exists():
        raise FileExistsError("The output folder already holds a record. Give a new folder.")
    not_listed = check_against_manifest(outputs, manifest)
    found = yardstick(manifest, outputs, sets, min_cell=min_cell, groups=groups,
                      only_groups=only_groups)
    check = found[CHECK_5]
    # Check 5 is a check of the pretrained model under the setting; it is not repeated as a
    # stop for a fine-tuned variant.
    if check[ONE_CATEGORY] and outputs.name == PRETRAINED:
        share = check[LARGEST_SHARE]
        raise RunStopped(
            "Check 5 of the input setting is not passed: one predicted category holds 90% or "
            "more of the no-implant exams read (its share: "
            f"{share if isinstance(share, str) else format(share, '.2f')}; exams read: "
            f"{check['no-implant exams with an output']}). "
            "The input setting is not accepted. No yardstick record was written, so the "
            "reading stage will not run. The outputs on the paired women made under this "
            "setting are to be deleted without being looked at. Exams by "
            f"predicted category: {json.dumps(check[CATEGORY_CELLS])}.")
    record = {
        "stage": "yardstick",
        "written (UTC)": now(),
        "code": code_version(),
        "limitation": outputs.limitation,
        "model": {"name": outputs.name, **outputs.identity()},
        "manifest": {"file sha256": manifest_sha256,
                     "outputs whose exam this manifest does not list": not_listed},
        "detector spacing read from the manifest column": (
            manifest.spacing_column or "none: the manifest has no such column"),
        "minimum women for a cut by group and for an estimate": min_cell,
        "yardstick": found,
    }
    (output_dir / EXPORT).mkdir(parents=True)
    with open(output_dir / EXPORT / "yardstick_record.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True, help="the manifest (CSV)")
    parser.add_argument("--run", dest="runs", action="append", required=True,
                        help="an inference run folder of the model; may be given more than once")
    parser.add_argument("--model-name", default=PRETRAINED,
                        help="the name the record gives the model (default: pretrained)")
    parser.add_argument("--set", dest="sets", action="append", default=None,
                        help="a set to take the yardstick from; may be given more than once "
                             "(default: development). Never test")
    parser.add_argument("--group-column", default=None, metavar="COLUMN",
                        help="a manifest column that names each woman's group; without it "
                             "her set is her group")
    parser.add_argument("--group", dest="groups", action="append", default=None,
                        metavar="VALUE", help="keep only the women of this group; may be "
                                              "given more than once. Needs --group-column")
    parser.add_argument("--output-dir", required=True, help="a new folder for the record")
    parser.add_argument("--spacing-column", default=None, metavar="COLUMN",
                        help="the manifest column the detector spacing is read from "
                             "(default: detector_spacing)")
    parser.add_argument("--min-cell", type=int, default=5,
                        help="the record is cut by group and implant status only where each "
                             "holds N women or more, and agreement on fewer than N women is not "
                             "estimated (default 5); every count is printed exactly")
    args = parser.parse_args(argv)
    if args.groups is not None and args.group_column is None:
        parser.error("--group needs --group-column")
    try:
        manifest = read_manifest(args.manifest, spacing_column=args.spacing_column)
        outputs = read_model_outputs(args.model_name, args.runs)
        groups = (read_groups(args.manifest, args.group_column)
                  if args.group_column is not None else None)
        record = write_yardstick(manifest, outputs, args.sets or ["development"],
                                 args.output_dir, min_cell=args.min_cell,
                                 manifest_sha256=sha256_of(args.manifest), groups=groups,
                                 only_groups=args.groups)
    except (RunStopped, ManifestError) as problem:
        raise SystemExit(str(problem)) from None
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
