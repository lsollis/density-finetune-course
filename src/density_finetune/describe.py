"""Describe the images a manifest points to, using counts only and no model.

    python -m density_finetune.describe --manifest PATH [--image-root PATH] [--sample N]
                                        [--value-bits N] [--by COLUMN]
                                        [--input-setting FILE]

For each view it reports the image modes and pixel sizes, which side of the image is brighter
(the breast side), and a summary of the stored pixel values. Given the bit depth it also reports
which way the grey scale runs: in a normally stored mammogram the air around the breast is a large
dark area, so far more pixels sit in the darkest twentieth of the range than in the brightest.
Each image is classed as dark background, bright background, or unclear. `--by COLUMN` splits
these counts by another manifest column as well as by implant status.

Given an input setting, it also reports how much breast tissue the setting's crop would remove
(non-background pixels outside the crop, as a share of all non-background pixels), and how many
paired women have an exam with an image smaller than the crop, and what that would do to their
pairs.

Counts of images by view, size, mode, and implant status are exact. Tables split by something
about the women (their set, or the `--by` column) print counts of 1 to 4 as "fewer than 5", and
no single image's smallest or largest value is ever printed. The output holds no identifier or
path, so it can be copied off the data machine. Run it before fixing the input setting.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from .config import load_input_setting
from .images import VIEWS
from .manifest import (IMPLANT_STATUS, QUARTILES, Manifest, least_known, mask, mask_part,
                       quantiles, read_manifest)
from .pairing import pair_moves, paired_woman_keys
from .preprocess import (
    BRIGHT,
    DARK,
    UNCLEAR,
    Preparation,
    _window,
    ends_of_scale,
    grey_scale_class,
)

#: A pixel is not background if its stored value is above this share of the full scale of the
#: pixel values. One threshold for every image.
BACKGROUND_SHARE_OF_FULL_SCALE = 0.05
#: An image is "cut" if the crop removes more than this share of its non-background pixels.
CUT_ABOVE_SHARE = 0.01
#: Where the crop removes pixels, as the image stands after the flip.
CROP_SIDES = ("above the crop", "below the crop", "left of the crop", "right of the crop")

GREY_SCALE_RULE = (
    "With D the share of an image's pixels in the lowest twentieth of the scale and B the "
    "share in the highest twentieth: dark background if D is at least twice B; bright "
    "background if B is at least twice D; unclear otherwise, and when both are 0. In a "
    "mammogram stored the usual way the air around the breast is dark and is the largest "
    "even area of the image.")


def read_column(manifest_path, column: str) -> dict[tuple[str, str], str]:
    """The values of one more column of the manifest, by exam and view. A blank is "blank"."""
    with open(manifest_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        names = {(name or "").strip(): name for name in (reader.fieldnames or [])}
        if column not in names:
            raise SystemExit(f"The manifest has no column named {column}.")
        return {
            ((row[names["exam_key"]] or "").strip(), (row[names["view"]] or "").strip()):
                (row[names[column]] or "").strip() or "blank"
            for row in reader}


def brighter_side(pixels: np.ndarray) -> str:
    """"left" or "right": which outer third of the image has the higher mean."""
    third = max(pixels.shape[1] // 3, 1)
    return "left" if pixels[:, :third].mean() > pixels[:, -third:].mean() else "right"


#: What is given of a share of pixels at an end of the scale, over images.
ENDS_QUANTILES = (*QUARTILES, "95th percentile")


def _exact(counter: Counter) -> dict:
    return {key: int(n) for key, n in sorted(counter.items(), key=lambda item: -item[1])}


def describe_images(
    manifest: Manifest, sample: int | None = None, seed: int = 0, min_cell: int = 0,
    value_bits: int | None = None, groups: dict[tuple[str, str], str] | None = None,
    group_name: str | None = None,
) -> dict:
    """Counts of image kinds and orientation by view, over the exams that can be scored.

    `sample` limits the description to that many exams, drawn at random with `seed`.
    Counts of images are exact, except in a table cut by a field that
    describes the women (the set; `groups`), where counts below `min_cell` are replaced by the
    words "fewer than N". With `value_bits` (the
    bit depth the pixel values are expected to have, for example 8), the images holding a
    larger value are counted by view, and which way the grey scale runs is counted by implant
    status and, if `groups` is given (see `read_column`), by its values too.
    """
    exams = _selected(manifest, sample, seed)
    # Images by view, size, and implant status are I (exact); a table cut by
    # the set or by `groups` is D and keeps `min_cell`.
    grey_cell = min_cell if groups else 0
    grey: dict[tuple[str, str], dict] = defaultdict(
        lambda: {"images": 0, BRIGHT: 0, UNCLEAR: 0, DARK: 0, "low": [], "high": []})

    kinds: dict[str, Counter] = defaultdict(Counter)
    sides: dict[str, Counter] = defaultdict(Counter)
    unreadable: Counter = Counter()
    # The largest stored value of an image, against the full scale: below, at, above. A count
    # in place of the value itself, which is one image's.
    against_scale: dict[str, Counter] = defaultdict(Counter)
    darker_third: dict[str, list[float]] = defaultdict(list)
    # Check 3: images whose median in the third opposite the breast is at or above the
    # background threshold, by implant status and set.
    far_third: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    threshold = (None if value_bits is None
                 else BACKGROUND_SHARE_OF_FULL_SCALE * (2 ** value_bits - 1))
    for exam in exams:
        for view in VIEWS:
            try:
                with Image.open(exam.image_paths[view]) as image:
                    kinds[view][f"mode {image.mode}, {image.width} wide by {image.height} high"] += 1
                    pixels = np.asarray(image)
            except OSError:
                unreadable[view] += 1
                continue
            if pixels.ndim == 2:
                side = brighter_side(pixels)
                sides[view][side] += 1
                third = max(pixels.shape[1] // 3, 1)
                dark = pixels[:, -third:] if side == "left" else pixels[:, :third]
                if value_bits is not None:
                    full = 2 ** value_bits - 1
                    against_scale[view]["below it" if pixels.max() < full else
                                        "at it" if pixels.max() == full else "above it"] += 1
                    low, high = ends_of_scale(pixels, value_bits)
                    group = (groups or {}).get((exam.exam_key, view), "all images")
                    cell = grey[(group, exam.implant_status)]
                    cell["images"] += 1
                    cell[grey_scale_class(low, high)] += 1
                    cell["low"].append(low)
                    cell["high"].append(high)
                darker_third[view].append(float(np.median(dark)))
                if threshold is not None:
                    cell = far_third[(exam.implant_status, exam.set or "no set")]
                    cell[0] += 1
                    cell[1] += float(np.median(dark)) >= threshold
            else:
                sides[view]["not single-channel"] += 1

    grey_report = {}
    if value_bits is not None:
        table: dict = {}
        for (group, status), cell in sorted(grey.items()):
            def ends(shares: list[float]) -> dict:
                return quantiles(shares, ENDS_QUANTILES, grey_cell, digits=4, unit="images")

            table.setdefault(group, {})[status] = {
                "images": mask(cell["images"], grey_cell),
                "images with a dark background": mask(cell[DARK], grey_cell),
                "images with a bright background": mask(cell[BRIGHT], grey_cell),
                "images that are unclear": mask(cell[UNCLEAR], grey_cell),
                "share of pixels in the lowest twentieth of the scale, over images":
                    ends(cell["low"]),
                "share of pixels in the highest twentieth of the scale, over images":
                    ends(cell["high"]),
            }
        grey_report = {"which way the grey scale runs": {
            "rule": GREY_SCALE_RULE,
            "full scale of the pixel values": 2 ** value_bits - 1,
            "images with a bright background, in all": sum(cell[BRIGHT] for cell in grey.values()),
            "images that are unclear, in all": sum(cell[UNCLEAR] for cell in grey.values()),
            f"by {group_name or 'all images'} and implant status": table,
        }}

    far_report = {}
    if threshold is not None:
        by_status = {status: [sum(cell[k] for (s, _), cell in far_third.items() if s == status)
                              for k in (0, 1)] for status in IMPLANT_STATUS}
        far_report = {"the third opposite the breast (side check)": {
            "a pixel is not background above the stored value": threshold,
            "such an image is": "one whose median stored value in that third is at or above "
                                "the threshold",
            "images measured and such images, by implant status and set": {
                status: {name: {"images measured": cell[0],
                                "such images": mask(cell[1], min_cell)}
                         for (s, name), cell in sorted(far_third.items()) if s == status}
                for status in IMPLANT_STATUS},
            "such images, by implant status": {
                status: raised for status, (_, raised) in by_status.items()},
            "such images are under 1% of the images of that implant status (the threshold "
            "is kept; otherwise it needs another look)": {
                status: (None if not measured else raised < 0.01 * measured)
                for status, (measured, raised) in by_status.items()},
        }}

    return {
        "exams in the manifest that can be scored": len(manifest.exams),
        "exams described": len(exams),
        "minimum cell size, for tables cut by a field that describes the women only": min_cell,
        **grey_report,
        **far_report,
        "by view": {
            view: {
                "images by mode and size": _exact(kinds[view]),
                "images by side of the brighter third": _exact(sides[view]),
                "images that could not be opened": unreadable[view],
                "median stored value of the darker third, over images": quantiles(
                    darker_third[view], QUARTILES, 0, unit="images"),
                **({} if value_bits is None else {
                    f"images by their largest stored value, against the full scale of "
                    f"{2 ** value_bits - 1}": {
                        name: against_scale[view][name]
                        for name in ("below it", "at it", "above it")}}),
            }
            for view in VIEWS
        },
    }


def _selected(manifest: Manifest, sample: int | None, seed: int) -> list:
    exams = list(manifest.exams)
    if sample is not None and sample < len(exams):
        exams = random.Random(seed).sample(exams, sample)
    return exams


def crop_loss(
    manifest: Manifest, preparation: Preparation, value_bits: int,
    sample: int | None = None, seed: int = 0, min_cell: int = 0,
) -> dict:
    """How much of each image the setting's crop removes, by view, pixel size, and implant status.

    For each image, after the setting's flip: the pixels above the background threshold that
    fall outside the crop, divided by all its pixels above the threshold. `value_bits` is the
    bit depth of the pixel values (12 for 12-bit values in a 16-bit file), which sets the full
    scale. An image smaller than the crop in either direction is counted and not measured.

    The share removed is also given by where it lies, as the image stands after the flip: above
    the crop, below it, to its left, and to its right. The strips above and below run the full
    width of the image; the strips to the left and right cover the rows the crop keeps. With
    the crop taken from the left edge, "right of the crop" is the side away from the chest
    wall. An image is counted as cut on a side if that side alone removes more than the share
    that makes an image "cut".

    Every table here is of images by view, pixel size, and implant status, so every count and
    quantile is exact; `min_cell` is not used and is kept for the caller.
    """
    min_cell = 0
    full_scale = 2 ** value_bits - 1
    threshold = BACKGROUND_SHARE_OF_FULL_SCALE * full_scale
    horizontal = {"left": "low", "center": "center", "right": "high"}[preparation.crop_horizontal]

    shares: dict[tuple, list[float]] = defaultdict(list)   # (grouping, group, status) -> shares
    by_side: dict[tuple, list[tuple]] = defaultdict(list)  # the same -> one tuple per image
    smaller: Counter = Counter()
    empty: Counter = Counter()
    above_scale = 0
    unreadable = 0
    exams = _selected(manifest, sample, seed)
    for exam in exams:
        for view in VIEWS:
            try:
                with Image.open(exam.image_paths[view]) as image:
                    pixels = np.asarray(image)
            except OSError:
                unreadable += 1
                continue
            if pixels.ndim != 2:
                unreadable += 1
                continue
            if view in preparation.flip_views:
                pixels = pixels[:, ::-1]
            height, width = pixels.shape
            groups = (("view", view), ("size", f"{width} wide by {height} high"))
            if pixels.max() > full_scale:
                above_scale += 1
            if height < preparation.height or width < preparation.width:
                for group in groups:
                    smaller[(*group, exam.implant_status)] += 1
                continue
            tissue = pixels > threshold
            total = int(tissue.sum())
            if total == 0:
                for group in groups:
                    empty[(*group, exam.implant_status)] += 1
                continue
            r0, r1, _ = _window(height, preparation.height, "center")
            c0, c1, _ = _window(width, preparation.width, horizontal)
            removed = 1.0 - int(tissue[r0:r1, c0:c1].sum()) / total
            sides = (int(tissue[:r0].sum()) / total, int(tissue[r1:].sum()) / total,
                     int(tissue[r0:r1, :c0].sum()) / total, int(tissue[r0:r1, c1:].sum()) / total)
            for group in groups:
                shares[(*group, exam.implant_status)].append(removed)
                by_side[(*group, exam.implant_status)].append(sides)

    def cell(grouping: str, group: str, status: str) -> dict:
        values = shares[(grouping, group, status)]
        cut = sum(1 for value in values if value > CUT_ABOVE_SHARE)
        # The images of the cell are those measured, those smaller than the crop, and those
        # with no pixel above the threshold. No small count may follow by subtraction.
        n_images = (len(values) + smaller[(grouping, group, status)]
                    + empty[(grouping, group, status)])
        measured_given = not 0 < n_images - len(values) < min_cell

        def of_measured(n: int):
            return mask_part(n, len(values), min_cell, measured_given)

        summary = {
            "images": n_images,
            "images measured": mask_part(len(values), n_images, min_cell),
            "images cut": of_measured(cut),
            "images smaller than the crop (not measured)": mask(
                smaller[(grouping, group, status)], min_cell),
            "images with no pixel above the threshold": mask(
                empty[(grouping, group, status)], min_cell),
        }
        if values:
            # Quantiles: none of fewer than twice the minimum cell, no
            # largest value, and the rule read on the number of images the counts leave known.
            known = least_known(summary["images measured"], len(values), n_images, min_cell)
            summary["share removed"] = quantiles(
                values, QUARTILES, min_cell, digits=4, known=known, unit="images measured")
            per_side = np.array(by_side[(grouping, group, status)])
            summary["images cut, by where the crop removes it"] = {
                name: of_measured(int((per_side[:, k] > CUT_ABOVE_SHARE).sum()))
                for k, name in enumerate(CROP_SIDES)}
            summary["share removed, by where the crop removes it"] = {
                name: quantiles(per_side[:, k], ("median", "upper quartile", "95th percentile"),
                                min_cell, digits=4, known=known, unit="images measured")
                for k, name in enumerate(CROP_SIDES)}
        return summary

    def table(grouping: str) -> dict:
        keys = {key[1] for source in (shares, smaller, empty) for key in source
                if key[0] == grouping}
        order = [view for view in VIEWS if view in keys] if grouping == "view" else sorted(keys)
        return {group: {status: cell(grouping, group, status) for status in IMPLANT_STATUS}
                for group in order}

    return {
        "exams examined": len(exams),
        "crop": {"height": preparation.height, "width": preparation.width,
                 "taken from the": preparation.crop_horizontal,
                 "views flipped first": list(preparation.flip_views)},
        "bit depth of the pixel values": value_bits,
        "a pixel is not background above the stored value": threshold,
        "an image is cut if the crop removes more than this share of such pixels": CUT_ABOVE_SHARE,
        "images with a stored value above the full scale (the bit depth is then wrong)": above_scale,
        "images that could not be read": unreadable,
        "by view and implant status": table("view"),
        "by pixel size and implant status": table("size"),
    }


def share_the_crop_removes(pixels: np.ndarray, view: str, preparation: Preparation,
                           value_bits: int) -> float | None:
    """For one stored image: the share of its pixels above the background threshold that the
    setting's crop removes, after the setting's flip. None if the image is smaller than the
    crop in either direction, or has no pixel above the threshold. The same measure as in
    `crop_loss`."""
    if view in preparation.flip_views:
        pixels = pixels[:, ::-1]
    height, width = pixels.shape
    if height < preparation.height or width < preparation.width:
        return None
    tissue = pixels > BACKGROUND_SHARE_OF_FULL_SCALE * (2 ** value_bits - 1)
    total = int(tissue.sum())
    if total == 0:
        return None
    horizontal = {"left": "low", "center": "center", "right": "high"}[preparation.crop_horizontal]
    r0, r1, _ = _window(height, preparation.height, "center")
    c0, c1, _ = _window(width, preparation.width, horizontal)
    return 1.0 - int(tissue[r0:r1, c0:c1].sum()) / total


def smaller_images_of_paired_women(manifest: Manifest, preparation: Preparation,
                                   min_cell: int = 0) -> dict:
    """For the paired women: the exams with an image smaller than the crop in either direction,
    and what leaving these exams out does to the primary pairs (see `pairing.pair_moves`).

    Every exam of the paired women is examined, whatever sample the rest of the report uses.
    Only the size of each image is read. The counts say what happens when a smaller image makes
    its exam not scorable, whatever the setting says is done with a smaller image.
    """
    if not manifest.has_exam_order:
        return {"not given": "the manifest has no `exam_order` column"}
    paired = paired_woman_keys(manifest)
    exams = [exam for exam in manifest.exams if exam.woman_key in paired]
    smaller: set[str] = set()
    unreadable = 0
    for exam in exams:
        for view in VIEWS:
            try:
                with Image.open(exam.image_paths[view]) as image:
                    width, height = image.size
            except OSError:
                unreadable += 1
                continue
            if height < preparation.height or width < preparation.width:
                smaller.add(exam.exam_key)
    return {
        "such an exam is": "an exam with an image smaller than the crop in either direction",
        "crop": {"height": preparation.height, "width": preparation.width},
        "the setting's rule for a smaller image": preparation.smaller_image,
        "exams of the paired women examined (all of them, with one image per view)": len(exams),
        "images that could not be read": unreadable,
        **pair_moves(manifest, smaller, min_cell=min_cell),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True, help="the manifest (CSV)")
    parser.add_argument("--image-root", default=None,
                        help="folder that relative image paths are taken from")
    parser.add_argument("--sample", type=int, default=None,
                        help="describe only this many exams, drawn at random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-cell", type=int, default=0,
                        help="replace counts below this number by 'fewer than N'")
    parser.add_argument("--value-bits", type=int, default=None,
                        help="bit depth the pixel values should have (8, or 12); images holding "
                             "a larger value are then counted by view")
    parser.add_argument("--by", default=None, metavar="COLUMN",
                        help="one more column of the manifest to split the grey-scale counts "
                             "by, besides implant status. Needs --value-bits")
    parser.add_argument("--input-setting", default=None,
                        help="an input setting (TOML); adds what its crop removes, and "
                             "supplies the bit depth")
    args = parser.parse_args(argv)
    setting = load_input_setting(args.input_setting) if args.input_setting is not None else None
    if setting is not None:
        if args.value_bits is not None and args.value_bits != setting.value_bits:
            parser.error(f"--value-bits {args.value_bits} disagrees with the input setting, "
                         f"which says {setting.value_bits}")
        args.value_bits = setting.value_bits

    if args.by is not None and args.value_bits is None:
        parser.error("--by needs --value-bits")

    manifest = read_manifest(args.manifest, image_root=args.image_root)
    groups = read_column(args.manifest, args.by) if args.by is not None else None
    report = {
        "manifest": manifest.counts(min_cell=args.min_cell),
        "images": describe_images(manifest, sample=args.sample, seed=args.seed,
                                  min_cell=args.min_cell, value_bits=args.value_bits,
                                  groups=groups, group_name=args.by),
    }
    if setting is not None:
        report["limitation"] = setting.limitation_line
        report["what the crop removes"] = {
            "input setting": setting.as_record(),
            **crop_loss(manifest, setting.preparation, args.value_bits, sample=args.sample,
                        seed=args.seed, min_cell=args.min_cell),
        }
        report["paired women and images smaller than the crop"] = (
            smaller_images_of_paired_women(manifest, setting.preparation,
                                           min_cell=args.min_cell))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
