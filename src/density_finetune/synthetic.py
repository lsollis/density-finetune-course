"""Made-up exams and a made-up manifest, for tests and for trying the pipeline end to end.

Nothing here resembles a real mammogram or a real person. The images are smoothed random noise
with a brighter ellipse on the exams marked as showing an implant; the reference categories are
drawn at random, so no model can be expected to agree with them.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .images import VIEWS
from .manifest import DENSITY_LETTERS, OPTIONAL_COLUMNS, REQUIRED_COLUMNS

_SETS_IN_TURN = ("train", "validation", "test")


def _made_up_image(
    rng: np.random.Generator, height: int, width: int, implant: bool, side: str = "left"
) -> np.ndarray:
    """Textured "tissue" on the left 60% of the image, dark background on the rest; a brighter
    ellipse inside the tissue if `implant`. With side="right" the image is mirrored."""
    coarse = rng.random((max(height // 50, 2), max(width // 50, 2)))
    image = np.asarray(
        Image.fromarray((40 + coarse * 140).astype(np.uint8)).resize((width, height), Image.BILINEAR)
    ).astype(np.float32)
    if implant:
        rows, columns = np.ogrid[:height, :width]
        ellipse = (((rows - height * 0.5) / (height * 0.3)) ** 2
                   + ((columns - width * 0.3) / (width * 0.25)) ** 2) <= 1
        image[ellipse] = 230
    image += rng.normal(0, 4, size=image.shape)
    image[:, int(width * 0.6):] = 0
    image = np.clip(image, 0, 255).astype(np.uint8)
    return image[:, ::-1].copy() if side == "right" else image


def make_synthetic_dataset(
    folder: str | Path,
    n_women: int = 6,
    exams_per_woman: int = 2,
    height: int = 2600,
    width: int = 2000,
    seed: int = 0,
    right_views_mirrored: bool = False,
    implant_patterns: Sequence[str] | None = None,
    sixteen_bit: bool = False,
    unit_patterns: Sequence[str] | None = None,
    years_between_exams: float = 1.5,
) -> Path:
    """Write made-up 8-bit PNG images and a manifest into `folder`; return the manifest's path.

    Women are assigned to train, validation, and test in turn. Each woman's exams alternate
    between no implant and implant, so every woman with two or more exams has both kinds.
    The made-up tissue is on the left of every image; with `right_views_mirrored` it is on the
    right in the R-CC and R-MLO images, so that left and right views face opposite ways.

    `implant_patterns` overrides the alternation: each pattern is a string of 0 and 1, one
    character per exam in exam order ("001" is two exams without an implant, then one with).
    Women take the patterns in turn, and `exams_per_woman` is then ignored.

    With `sixteen_bit` the same images are written as 16-bit PNG files holding 12-bit values
    (every value multiplied by 16), in place of 8-bit files.

    `unit_patterns` names a made-up unit for each exam, one letter per exam in exam order
    ("AAB"); women take the patterns in turn, and without it every exam is from unit A. Exams
    are `years_between_exams` apart. No exam is left out and none has the cancer flag.
    """
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    rows = []
    for w in range(n_women):
        woman_key = f"SYN-W{w + 1:04d}"
        set_name = _SETS_IN_TURN[w % len(_SETS_IN_TURN)]
        pattern = (implant_patterns[w % len(implant_patterns)] if implant_patterns
                   else "01" * exams_per_woman)[: None if implant_patterns else exams_per_woman]
        for e, flag in enumerate(pattern):
            exam_key = f"{woman_key}-E{e + 1}"
            implant = flag == "1"
            reference = DENSITY_LETTERS[int(rng.integers(len(DENSITY_LETTERS)))]
            units = unit_patterns[w % len(unit_patterns)] if unit_patterns else "A"
            unit = f"made-up unit {units[e % len(units)]}"
            for view in VIEWS:
                relative = Path("images") / f"{exam_key}_{view}.png"
                side = "right" if right_views_mirrored and view.startswith("R-") else "left"
                pixels = _made_up_image(rng, height, width, implant, side)
                if sixteen_bit:
                    pixels = pixels.astype(np.uint16) * 16
                Image.fromarray(pixels).save(folder / relative)
                rows.append({
                    "woman_key": woman_key,
                    "exam_key": exam_key,
                    "view": view,
                    "image_path": relative.as_posix(),
                    "density_reference": reference,
                    "set": set_name,
                    "implant": "1" if implant else "0",
                    "exam_order": str(e + 1),
                    "left_out": "",
                    "unit_model": unit,
                    "detector_spacing": "0.070",
                    "prior_breast_cancer": "0",
                    "years_from_first_exam": f"{e * years_between_exams:.2f}",
                })

    manifest_path = folder / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMNS + OPTIONAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path


def probabilities_with_score(score: float) -> tuple[float, float, float, float]:
    """Four made-up probabilities whose mean category is `score` (from 1 to 4): the weight is
    put on the two categories on either side of it."""
    if not 1 <= score <= 4:
        raise ValueError("A score runs from 1 to 4.")
    lower = min(int(score), 3)
    upper_share = round(score - lower, 8)
    probabilities = [0.0, 0.0, 0.0, 0.0]
    probabilities[lower - 1] = 1 - upper_share
    probabilities[lower] = upper_share
    return tuple(probabilities)


def write_made_up_run(run_dir: str | Path, manifest_path: str | Path, scores, *,
                      weights: str = "made-up weights", setting_name: str = "made-up",
                      setting_sha256: str = "made-up setting",
                      limitation: str = "Limitation: made-up outputs.") -> Path:
    """Write a folder that looks like a finished inference run, with made-up outputs.

    `scores` maps an exam key to the score its made-up output is to have, or to four
    probabilities. Exams of the manifest that it does not name have no output. No model is run.
    The record says that the outputs are made up, so the folder cannot be taken for a real run.
    """
    import json

    from .config import sha256_of
    from .manifest import read_manifest

    run_dir = Path(run_dir)
    (run_dir / "stays_on_data_machine").mkdir(parents=True)
    (run_dir / "export").mkdir(parents=True)
    manifest = read_manifest(manifest_path)
    with open(run_dir / "stays_on_data_machine" / "predictions.csv", "w", newline="",
              encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("woman_key", "exam_key", "exam_order", "implant", "set",
                         "density_reference", "p_a", "p_b", "p_c", "p_d", "grey_scale_unclear"))
        for exam in manifest.exams:
            if exam.exam_key not in scores:
                continue
            value = scores[exam.exam_key]
            p = probabilities_with_score(value) if isinstance(value, (int, float)) else value
            writer.writerow([
                exam.woman_key, exam.exam_key,
                "" if exam.exam_order is None else exam.exam_order, int(exam.implant),
                exam.set or "",
                "" if exam.density_reference is None else DENSITY_LETTERS[exam.density_reference],
                *(f"{x:.8f}" for x in p), 0])
    record = {
        "stage": "inference", "complete": True, "made up": True, "limitation": limitation,
        "code": {"commit": "made-up"},
        "input setting": {"name": setting_name, "file sha256": setting_sha256},
        "weights": {"kind": "made-up", "file sha256": weights},
        "manifest": {"file sha256": sha256_of(manifest_path)},
    }
    with open(run_dir / "export" / "run_record.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return run_dir
