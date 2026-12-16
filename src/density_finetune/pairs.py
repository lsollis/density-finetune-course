"""Write the pairs to a file, once, before any paired exam is scored.

    python -m density_finetune.pairs --manifest PATH --output-dir DIR
                                     [--input-setting FILE] [--image-root DIR]
                                     [--spacing-column COLUMN] [--same-scale-within SHARE]
                                     [--do-not-move-pairs] [--cancer-flag-keeps-a-pair-out]
                                     [--mark-column COLUMN]
                                     [--min-cell N]

For every paired woman it writes which no-implant exam is compared with which implant exam, the
direction, whether the two exams come from the same unit model, have the same detector spacing
and the same prior breast cancer flag, and the years between them.

If the two exams are on different scales (spacings more than 2% apart), the pair moves to two
exams of the same runs on the same scale, skipping as few exams as possible; if there are none,
the pair is left off that line. The original pair is always kept beside the moved one. A pair
whose exams differ in the cancer flag is marked, and only dropped with
`--cancer-flag-keeps-a-pair-out`.

With `--input-setting`, every exam of the paired women is first prepared from its images, and an
exam that cannot be prepared (an image smaller than the crop, a bright background, a missing file)
is skipped in favour of the next scorable exam of the same run. Without it, the pairs come from
the manifest alone and no image is opened.

No model is loaded and no model output is read. The file shows the pairs were fixed before any
output on a paired woman was seen, and the reading stage checks its checksum.

It writes two folders:

    stays_on_data_machine/   pairs.csv: one row per paired woman, with identifiers.
                             crop_shares.csv: for each exam of the paired women, the mean
                             share of the breast the crop removes.
                             not_scorable_under_the_setting.csv: exams that could not be
                             prepared, with the reason. These stay on the data machine.
    export/                  pairs_record.json: the code commit, the input setting, the
                             checksums of the manifest and of pairs.csv, and counts.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Collection
from pathlib import Path

import numpy as np
from PIL import Image

from .config import ConfigError, InputSetting, load_input_setting, sha256_of
from .describe import CUT_ABOVE_SHARE, share_the_crop_removes
from .estimates import SHARE_IN_WORDS, TOTAL_IN_WORDS_BELOW_10, places_for, share_in_words
from .images import VIEWS
from .manifest import (IMPLANT_STATUS, Manifest, ManifestError, is_given, least_known, mask,
                       mask_part, quantiles, read_manifest)
from .pairing import (
    PairingError,
    derive_pairings,
    DIRECTIONS,
    LEFT_WITHOUT_NOT_MASKED,
    SAME_SCALE_WITHIN,
    pair_moves,
    paired_woman_keys,
    pairing_counts,
    split_report,
)
from .preprocess import BRIGHT_BACKGROUND, UNCLEAR_GREY_SCALE, NotScorable, load_exam_views
from .runrecord import RunStopped, code_version, now, stop_on_repeated_views

#: The first block is the original pair (before any other rule is applied): the line "all
#: women" reads it. The second block is the pair the line without the pairs on two scales reads, which is the same
#: pair unless it was moved to the same scale. `marked` is 1 for a woman marked in the column named with
#: `--mark-column`.
PAIR_COLUMNS = ("woman_key", "direction", "runs", "no_implant_exam_key", "implant_exam_key",
                "adjacent", "no_pair_reason", "unit_model", "detector_spacing",
                "prior_breast_cancer", "signed_years",
                "moved_to_the_same_scale", "primary_no_implant_exam_key",
                "primary_implant_exam_key", "in_primary_comparison", "kept_out_reason",
                "primary_unit_model", "primary_prior_breast_cancer", "primary_signed_years",
                "marked")
SERVER_ONLY = "stays_on_data_machine"
EXPORT = "export"


def check_paired_exams(manifest: Manifest, input_setting: InputSetting, progress_every: int = 0):
    """Prepare every scorable exam of the paired women as the setting says, from its images.

    Returns (reasons, unclear, number of exams checked): `reasons` maps the exam key of each
    exam that cannot be prepared to its reason; `unclear` holds the keys of exams with an image
    whose grey scale is unclear, which are prepared as stored.
    """
    paired = paired_woman_keys(manifest)
    exams = [exam for exam in manifest.exams if exam.woman_key in paired]
    reasons: dict[str, str] = {}
    unclear: set[str] = set()
    for index, exam in enumerate(exams, start=1):
        marks: set = set()
        try:
            load_exam_views(exam.image_paths, input_setting.preparation,
                            input_setting.image_mode, value_bits=input_setting.value_bits,
                            marks=marks)
        except NotScorable as problem:
            reasons[exam.exam_key] = problem.reason
        if UNCLEAR_GREY_SCALE in marks:
            unclear.add(exam.exam_key)
        if progress_every and index % progress_every == 0:
            print(f"{index} of {len(exams)} exams checked", flush=True)
    return reasons, unclear, len(exams)


#: The crop is said to differ by implant status if, in any view, among the exams of
#: the primary pairs, the share of images cut differs by more than this many percentage points,
#: or the median share removed by more than the second number.
CUT_SHARE_POINTS = 10.0
MEDIAN_SHARE_POINTS = 2.0
CROP_SENTENCE = (
    "The model's input is a fixed window; it removed more of the breast picture from {more} "
    "than from the same women's other exams, so the difference found may partly reflect the "
    "window.")
CROP_SENTENCE_BOTH = (
    "The model's input is a fixed window; it removed different amounts of the breast picture "
    "from implant exams and from the same women's exams without an implant, more from one in "
    "some views and more from the other in others, so the difference found may partly reflect "
    "the window.")
CROP_SIDES_WORDS = {"implant": "implant exams", "no implant": "exams without an implant"}
CROP_DIFFERS = (
    "the crop differs by implant status (in either direction: in any view, images cut "
    "differ by more than 10 percentage points, or the median share removed by more than 2)")


def crop_shares(manifest: Manifest, input_setting: InputSetting, exam_keys: Collection[str]
                ) -> dict[str, dict[str, float]]:
    """For each named exam, the share of the breast the setting's crop removes from each of
    its images (see `describe.share_the_crop_removes`). An image that cannot be measured is
    left out. Pixels are read; no model output is."""
    shares: dict[str, dict[str, float]] = {}
    for exam in manifest.exams:
        if exam.exam_key not in exam_keys:
            continue
        shares[exam.exam_key] = {}
        for view in VIEWS:
            try:
                with Image.open(exam.image_paths[view]) as image:
                    pixels = np.asarray(image)
            except OSError:
                continue
            if pixels.ndim != 2:
                continue
            share = share_the_crop_removes(pixels, view, input_setting.preparation,
                                           input_setting.value_bits)
            if share is not None:
                shares[exam.exam_key][view] = share
    return shares


MEDIAN_NOT_GIVEN = "not given: one of the two medians is not given"


def crop_by_implant_status(pairings, shares: dict[str, dict[str, float]], min_cell: int) -> dict:
    """Whether the crop differs by implant status, among the exams of the pairs of the headline (every original pair): for
    each view, the share of images cut and the median share removed, on implant exams and on
    no-implant exams, and whether they differ by more than the rule allows, in either
    direction."""
    exams = {"implant": [], "no implant": []}
    for pairing in pairings:
        if pairing.has_pair:
            exams["implant"].append(pairing.implant_exam.exam_key)
            exams["no implant"].append(pairing.no_implant_exam.exam_key)
    by_view: dict = {}
    more_from: set[str] = set()
    for view in VIEWS:
        cell: dict = {}
        numbers = {}
        in_words = {}
        median_shown = {}
        for status, keys in exams.items():
            values = [shares[key][view] for key in keys if view in shares.get(key, {})]
            # The share of images cut is a share beside its count: the
            # images measured beside the exams of the pairs, the share in words where its
            # count or what is left is small, and fewer places where the count is in words.
            measured = mask_part(len(values), len(keys), min_cell)
            cell[status] = {"images measured": measured}
            if len(values) >= max(min_cell, 1):
                n_cut = sum(1 for value in values if value > CUT_ABOVE_SHARE)
                cut = 100.0 * n_cut / len(values)
                median = 100.0 * float(np.median(values))
                numbers[status] = (cut, median)
                places = 3 if is_given(measured) else places_for(len(values), False)
                in_words[status] = share_in_words(
                    n_cut, len(values),
                    str(len(values)) if is_given(measured) else "the images measured", min_cell)
                if in_words[status] is None and places is None:
                    in_words[status] = TOTAL_IN_WORDS_BELOW_10
                cell[status]["images cut, percent"] = (
                    in_words[status] if in_words[status] is not None
                    else round(cut, places - 2))
                # A median needs twice the minimum cell, read
                # on the number of images the printed count leaves known.
                median_shown[status] = quantiles(
                    values, ("median",), min_cell, digits=2, scale=100.0, unit="images measured",
                    known=least_known(measured, len(values), len(keys), min_cell))["median"]
                cell[status]["median share removed, percent"] = median_shown[status]
        if len(numbers) == 2:
            cut_gap = numbers["implant"][0] - numbers["no implant"][0]
            median_gap = numbers["implant"][1] - numbers["no implant"][1]
            cell["implant minus no implant, percentage points"] = {
                "images cut": (SHARE_IN_WORDS if any(in_words.values())
                               else round(cut_gap, 1)),
                "median share removed": (
                    round(median_gap, 2) if all(is_given(m) for m in median_shown.values())
                    else MEDIAN_NOT_GIVEN)}
            if cut_gap > CUT_SHARE_POINTS or median_gap > MEDIAN_SHARE_POINTS:
                more_from.add("implant")
            if cut_gap < -CUT_SHARE_POINTS or median_gap < -MEDIAN_SHARE_POINTS:
                more_from.add("no implant")
        by_view[view] = cell
    if len(more_from) == 1:
        sentence = CROP_SENTENCE.format(more=CROP_SIDES_WORDS[next(iter(more_from))])
    elif more_from:
        sentence = CROP_SENTENCE_BOTH
    else:
        sentence = None
    return {
        "among": "the exams of the pairs of the headline: every original pair",
        "the share removed is": "of all the pixels of an image that are not background, an "
                                "implant included",
        "an image is cut if the crop removes more than this share of such pixels":
            CUT_ABOVE_SHARE,
        CROP_DIFFERS: bool(more_from),
        "sentence that every result then carries": sentence,
        "the side cut more, over the views and measures that pass a limit": (
            "neither: no view and measure passes a limit" if not more_from else
            CROP_SIDES_WORDS[next(iter(more_from))] if len(more_from) == 1 else
            "implant exams in some and exams without an implant in others: the table by view "
            "goes into the report beside the sentence"),
        "by view": by_view,
    }


def read_marked_women(manifest_path: str | Path, column: str) -> set[str]:
    """The women with a mark in one column of the manifest: any row of hers where the column
    is not blank and not 0."""
    with open(manifest_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if column not in (reader.fieldnames or []):
            raise RunStopped(f"The manifest has no column named {column}.")
        return {row["woman_key"].strip() for row in reader
                if (row[column] or "").strip() not in ("", "0")}


def write_pairs(manifest: Manifest, output_dir: str | Path, *, min_cell: int = 5,
                manifest_sha256: str | None = None,
                input_setting: InputSetting | None = None, progress_every: int = 0,
                decided_on_women_left_without_a_pair: bool = False,
                move_to_same_scale: bool = True, same_scale_within: float = SAME_SCALE_WITHIN,
                cancer_flag_keeps_out: bool = False,
                marked_women: Collection[str] | None = None,
                mark_column: str | None = None) -> dict:
    """Derive the pairs, write them, and return the record. Raises `FileExistsError` if the
    output folder already holds pairs, and `RunStopped` if the pairs cannot be derived, or if
    an exam not scorable under the setting leaves a paired woman with no primary pair and no
    decision on that is given."""
    stop_on_repeated_views(manifest)
    output_dir = Path(output_dir)
    server_only, export = output_dir / SERVER_ONLY, output_dir / EXPORT
    if server_only.exists() or export.exists():
        raise FileExistsError("The output folder already holds a run. Give a new folder.")
    if not manifest.has_exam_order:
        raise RunStopped("The manifest has no `exam_order` column, so a woman's exams cannot "
                         "be put in order.")
    reasons: dict[str, str] = {}
    unclear: set[str] = set()
    n_checked = 0
    if input_setting is not None:
        reasons, unclear, n_checked = check_paired_exams(manifest, input_setting, progress_every)
    try:
        pairings = derive_pairings(
            manifest, {exam.exam_key for exam in manifest.exams} - set(reasons),
            move_to_same_scale=move_to_same_scale, same_scale_within=same_scale_within,
            cancer_flag_keeps_out=cancer_flag_keeps_out)
        moves = pair_moves(manifest, reasons, min_cell=min_cell)
    except PairingError as problem:
        raise RunStopped(str(problem)) from None
    shares: dict[str, dict[str, float]] = {}
    if input_setting is not None:
        paired = paired_woman_keys(manifest)
        shares = crop_shares(manifest, input_setting, {
            exam.exam_key for exam in manifest.exams
            if exam.woman_key in paired and exam.exam_key not in reasons})
    n_left_without = moves.pop(LEFT_WITHOUT_NOT_MASKED)
    if n_left_without and not decided_on_women_left_without_a_pair:
        raise RunStopped(
            f"{n_left_without} paired woman (women) would be left with no primary pair, because "
            "an exam is not scorable under the input setting. The pairs are not fixed until a "
            "decision on these women is made. Nothing was written. After the decision, give "
            "--decided-on-women-left-without-a-pair.")

    server_only.mkdir(parents=True)
    export.mkdir(parents=True)
    with open(server_only / "pairs.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PAIR_COLUMNS)
        for pairing in sorted(pairings, key=lambda p: p.woman_key):
            writer.writerow((
                pairing.woman_key, pairing.direction, pairing.n_runs,
                pairing.no_implant_exam.exam_key if pairing.has_pair else "",
                pairing.implant_exam.exam_key if pairing.has_pair else "",
                "" if pairing.adjacent is None else int(pairing.adjacent),
                pairing.no_pair_reason or "",
                pairing.unit_model or "", pairing.detector_spacing or "",
                pairing.prior_breast_cancer or "",
                "" if pairing.signed_years is None else f"{pairing.signed_years:.2f}",
                int(pairing.moved),
                pairing.primary_no_implant_exam.exam_key if pairing.has_pair else "",
                pairing.primary_implant_exam.exam_key if pairing.has_pair else "",
                int(pairing.in_primary_comparison),
                "; ".join(pairing.left_out_of_primary),
                pairing.primary_unit_model or "", pairing.primary_prior_breast_cancer or "",
                ("" if pairing.primary_signed_years is None
                 else f"{pairing.primary_signed_years:.2f}"),
                "" if marked_women is None else int(pairing.woman_key in marked_women),
            ))
    with open(server_only / "not_scorable_under_the_setting.csv", "w", newline="",
              encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("exam_key", "reason"))
        writer.writerows(sorted(reasons.items()))

    if input_setting is not None:
        with open(server_only / "crop_shares.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("exam_key", "images_measured", "mean_share_removed"))
            for key, by_view in sorted(shares.items()):
                writer.writerow((key, len(by_view), f"{np.mean(list(by_view.values())):.6f}"
                                 if by_view else ""))

    if input_setting is not None:
        with open(server_only / "exams_with_an_unclear_grey_scale.csv", "w", newline="",
                  encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("exam_key",))
            writer.writerows((key,) for key in sorted(unclear))

    status_of = {exam.exam_key: exam.implant_status for exam in manifest.all_exams}
    woman_of = {exam.exam_key: exam.woman_key for exam in manifest.all_exams}
    bright = {key for key, reason in reasons.items() if reason == BRIGHT_BACKGROUND}
    n_women_touched = len({woman_of[key] for key in unclear | bright})
    by_reason: dict[str, dict] = {}
    for key, reason in reasons.items():
        by_reason.setdefault(reason, dict.fromkeys(IMPLANT_STATUS, 0))[status_of[key]] += 1
    in_a_pair = {exam.exam_key for p in pairings if p.has_pair
                 for exam in (p.implant_exam, p.no_implant_exam)}
    record = {
        "stage": "pairs",
        "written (UTC)": now(),
        "code": code_version(),
        "made from": (
            "the manifest alone; no image and no model output was read"
            if input_setting is None else
            "the manifest, and the images of the paired women's exams prepared as the input "
            "setting says; no model was loaded and no model output was read"),
        "limitation": None if input_setting is None else input_setting.limitation_line,
        "input setting": None if input_setting is None else input_setting.as_record(),
        "exams of the paired women checked against the setting": n_checked,
        "of them, not scorable under the setting, by reason and implant status": {
            reason: {status: mask(n, min_cell) for status, n in cells.items()}
            for reason, cells in sorted(by_reason.items())},
        "what the exams not scorable under the setting do to the primary pairs": {
            "such an exam is": "an exam not scorable under the input setting, for any reason",
            **moves},
        "women left with no primary pair by such an exam: a decision was given":
            decided_on_women_left_without_a_pair,
        "of them, with an image whose grey scale is unclear (prepared as stored)": mask(
            len(unclear), min_cell),
        "exams of a primary pair with an image whose grey scale is unclear": mask(
            len(unclear & in_a_pair), min_cell),
        "paired women with an exam that holds an image with a bright background or an unclear "
        "grey scale": mask(n_women_touched, min_cell),
        "such images touch 5 or more paired women (the setting then needs a decision "
        "before it is fixed)": n_women_touched >= 5,
        "what the crop removes, by implant status": (
            "not measured: no input setting was given" if input_setting is None
            else crop_by_implant_status(pairings, shares, min_cell)),
        "manifest": {"file sha256": manifest_sha256, **manifest.counts(min_cell=min_cell)},
        "detector spacing read from the manifest column": (
            manifest.spacing_column or "none: the manifest has no such column"),
        "rules applied to the pairs": {
            "two exams are on the same scale when their spacings agree to within":
                same_scale_within,
            "a pair on two scales moves to two exams of the woman on the same scale":
                move_to_same_scale,
            "a pair whose exams differ in the flag for prior breast cancer is kept out of the "
            "line without the pairs on two scales": cancer_flag_keeps_out,
        },
        "women marked": (
            "none: no mark column was named" if marked_women is None else {
                "manifest column": mark_column,
                "paired women marked, by direction": {
                    direction: mask(sum(1 for p in pairings if p.direction == direction
                                        and p.woman_key in marked_women), min_cell)
                    for direction in DIRECTIONS},
                "of them, on the line without the pairs on two scales": mask(
                    sum(1 for p in pairings if p.in_primary_comparison
                        and p.woman_key in marked_women), min_cell),
            }),
        "pairs file": {"file": "pairs.csv", "file sha256": sha256_of(server_only / "pairs.csv")},
        "minimum cell size": min_cell,
        "pairing": pairing_counts(pairings, min_cell=min_cell),
        "split": split_report(manifest, min_cell=min_cell),
    }
    with open(export / "pairs_record.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True, help="the manifest (CSV)")
    parser.add_argument("--output-dir", required=True, help="a new folder for the pairs")
    parser.add_argument("--input-setting", default=None,
                        help="the input setting, once it is fixed: every exam of the paired "
                             "women is then checked against it from its images")
    parser.add_argument("--image-root", default=None,
                        help="folder that relative image paths are taken from")
    parser.add_argument("--same-scale-within", type=float, default=SAME_SCALE_WITHIN,
                        help="two exams are on the same scale when their spacings agree to "
                             "within this share (default 0.02)")
    parser.add_argument("--do-not-move-pairs", action="store_true",
                        help="leave a pair on two scales as it is, off the line without the "
                             "pairs on two scales, in place of moving it to two exams on the "
                             "same scale")
    parser.add_argument("--cancer-flag-keeps-a-pair-out", action="store_true",
                        help="take a pair off the line without the pairs on two scales when "
                             "its two exams differ in the flag for prior breast cancer (off by "
                             "default: the pair is marked and stays)")
    parser.add_argument("--mark-column", default=None, metavar="COLUMN",
                        help="a manifest column that marks women (not blank and not 0 on any "
                             "row of hers); the pairs file carries the mark")
    parser.add_argument("--decided-on-women-left-without-a-pair", action="store_true",
                        help="write the pairs although an exam not scorable under the setting "
                             "leaves a paired woman with no primary pair; only after a decision "
                             "on these women has been made")
    parser.add_argument("--spacing-column", default=None, metavar="COLUMN",
                        help="the manifest column the detector spacing is read from "
                             "(default: detector_spacing)")
    parser.add_argument("--min-cell", type=int, default=5,
                        help="counts from 1 to N-1 are replaced by 'fewer than N' (default 5)")
    args = parser.parse_args(argv)
    try:
        manifest = read_manifest(args.manifest, image_root=args.image_root,
                                 spacing_column=args.spacing_column)
    except ManifestError as problem:
        raise SystemExit(str(problem)) from None
    try:
        setting = (load_input_setting(args.input_setting)
                   if args.input_setting is not None else None)
        marked = (read_marked_women(args.manifest, args.mark_column)
                  if args.mark_column is not None else None)
        record = write_pairs(manifest, args.output_dir, min_cell=args.min_cell,
                             move_to_same_scale=not args.do_not_move_pairs,
                             same_scale_within=args.same_scale_within,
                             cancer_flag_keeps_out=args.cancer_flag_keeps_a_pair_out,
                             marked_women=marked, mark_column=args.mark_column,
                             manifest_sha256=sha256_of(args.manifest), input_setting=setting,
                             progress_every=100,
                             decided_on_women_left_without_a_pair=(
                                 args.decided_on_women_left_without_a_pair))
    except (RunStopped, ConfigError) as problem:
        raise SystemExit(str(problem)) from None
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
