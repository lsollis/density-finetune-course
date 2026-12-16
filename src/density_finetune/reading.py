"""The reading stage: the paired comparison and agreement with the radiologist.

    python -m density_finetune.reading --manifest PATH --pairs DIR --yardstick DIR
                                       --decision-record FILE --output-dir DIR
                                       --model pretrained RUN [RUN ...]
                                       [--model VARIANT:SEED RUN [RUN ...]] ...
                                       [--spacing-not-known-accepted] [--draws N] [--min-cell N]

This is the only stage that looks at model outputs on the paired women, and only in summaries.
Before it reads any output it checks that it has the yardstick's record and a complete decision
record, and that the checksums in the decision record match the pairs file, the input setting,
and the yardstick record it is given.

Pairs come only from the pairs file. If a model has no output for an exam in a woman's pair, she
is left out of this reading and counted; no other exam replaces it. If 5 or more women are left
out this way, the stage stops.

For the pretrained model and each fine-tuned variant (seeds together) it reports:

- the shift in score (implant exam minus no-implant exam) on each line of the comparison: all
  women (the headline); without the pairs on two scales; same unit model; different unit
  models; without pairs that differ in the prior breast cancer flag; without women with a date
  disagreement; without women with more than two runs; and all exams of each woman. For each
  line: the average of the two direction means, each direction's mean, half their difference,
  the plain mean, and straight-line fits against the years between the exams and against the
  difference in how much the crop removes;
- the same for the score minus the radiologist's category;
- the table of predicted categories at the implant exam against the no-implant exam;
- agreement with the radiologist (quadratic-weighted kappa, exact agreement, agreement within
  one category, mean difference) on the test women's implant and no-implant exams and on the
  development women's exams;
- the extra measures for comparison with other studies (`comparison.py`), in their own block;
- for a variant, each of these minus the pretrained model's, and the verdict: one word from the
  implant exams, always given with the change on exams without an implant and its own word.

Intervals resample women (10,000 draws, percentile limits, 95%), within each direction for the
paired comparison, with the seed from the decision record. Measures and the counts they rest on
are printed exactly, to four places; a line is only split by direction when both directions hold
at least `--min-cell` women (default 5).

The output, `export/reading_record.json`, holds no identifier and no path.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .comparison import added_measures
from .config import sha256_of
from .decision import check_against_files, load_decision_record
from .estimates import (DRAWS, EXACT_KAPPA_DIFFERENCE, NOT_CUT, NOT_ENOUGH, SD_BY_DIRECTION,
                        agreement_estimates, counts_by_direction, direction_cut_made,
                        kappa_between_parts, paired_estimates, tables_by_woman)
from .manifest import Manifest, ManifestError, read_manifest
from .outputs import (EXPORT, SERVER_ONLY, ModelOutputs, check_against_manifest,
                      read_model_outputs)
from .pairing import DIFFERENT, DIRECTIONS, NOT_KNOWN, SAME
from .runrecord import RunStopped, code_version, now
from .yardstick import CHECK_5, ONE_CATEGORY

PRETRAINED = "pretrained"
#: With this many women left without a pair because an exam has no output, the stage
#: stops.
MAX_WOMEN_LOST = 5
#: The margin for "no fall shown".
NO_FALL_MARGIN = 0.10
IMPROVED = "improved agreement with the radiologist's call on implant exams"
LOWER = "lower agreement with the radiologist's call on implant exams"
NOT_DETERMINED = "not determined at this size"
FELL = "fell"
NO_FALL = "no fall shown"
NO_DIFFERENCE = "not given: the difference in kappa is not given"
K5_WORDS = "the verdict words"
KAPPA_DIFFERENCE = "difference in quadratic-weighted kappa, this variant minus the pretrained model"
REPORT_SAYS = ("what the report says; the two differences and their intervals above are given "
               "with it, never one alone")
SHARES = ("share of women whose predicted category at the implant exam is higher, the same, "
          "or lower than at the no-implant exam")
MOVES = ("higher", "the same", "lower")
IMPLANT_EXAMS = "implant exams of the test women"
NO_IMPLANT_EXAMS = ("no-implant exams of the test women", "exams of the development women")

# The lines of every table of the paired comparison, in this order.
ALL_WOMEN = "all women"
WITHOUT_TWO_SCALES = "without the pairs on two scales"
SAME_UNIT = "same model of unit"
DIFFERENT_UNITS = "different models of unit"
HOLDS_TWO_SCALES = " (this line holds the pairs on two scales as well)"
UNIT_NOT_KNOWN = "model of unit not known"
WITHOUT_CANCER_FLAG = "without the pairs with a change in the prior breast cancer flag"
WITHOUT_DATE_DOUBT = "without the women with a date disagreement"
WITHOUT_MORE_RUNS = "without the women with more than two runs"
ADJACENT_ONLY = "only pairs of two exams next to each other in exam order"
ALL_EXAMS = ("all exams (each woman's mean over her implant exams minus her mean over her "
             "no-implant exams)")
NO_WOMAN = "not given: no woman on this line"
LINE_YEARS = "line against the signed years between the exams (implant exam minus no-implant exam)"
LINE_CROP = ("line against the difference in the mean share of the breast the crop removes "
             "(implant exam minus no-implant exam)")
ASSUMPTIONS = [
    "The average of the two direction means rests on two assumptions. (1) Time alone moves "
    "the score by the same amount in both groups. (2) An implant has the same effect on the "
    "score whether it is placed or removed; that is, a breast after removal counts as a "
    "breast without an implant. If the second does not hold, the average is an average of "
    "two different effects, and the two direction means are what should be read.",
    "Half the difference of the direction means is what time, the unit, and any difference "
    "between placing and removing an implant add up to. The design cannot separate those three.",
    "Agreement is agreement with the radiologist's call, which is a reference and not the truth.",
]


@dataclass(frozen=True)
class PairRow:
    """One woman's row of the pairs file."""

    woman_key: str
    direction: str
    n_runs: int
    first: tuple[str, str] | None        # (implant exam, no-implant exam) as originally formed
    primary: tuple[str, str] | None      # the pair the line without the pairs on two scales reads
    adjacent: bool
    moved: bool
    in_primary: bool                     # on the line without the pairs on two scales
    unit_model_first: str                # of the original pair
    cancer_flag_first: str
    unit_model: str                      # of the pair the line without the pairs on two scales reads
    cancer_flag: str
    years_first: float
    years_primary: float
    marked: bool | None


def _number(text: str) -> float:
    return float(text) if text else float("nan")


def read_pairs(pairs_dir: str | Path) -> tuple[list[PairRow], dict, str]:
    """The rows of the pairs file, its record, and the file's checksum. Stops if the file is
    not the one its record describes."""
    pairs_dir = Path(pairs_dir)
    try:
        with open(pairs_dir / EXPORT / "pairs_record.json", encoding="utf-8") as handle:
            record = json.load(handle)
        checksum = sha256_of(pairs_dir / SERVER_ONLY / "pairs.csv")
    except (OSError, ValueError):
        raise RunStopped("The pairs folder has no readable pairs file and record. The pairs "
                         "are written before any output is read.") from None
    if record.get("stage") != "pairs" or record["pairs file"]["file sha256"] != checksum:
        raise RunStopped("The pairs file is not the one its record describes.")
    rows = []
    with open(pairs_dir / SERVER_ONLY / "pairs.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            has_pair = bool(row["implant_exam_key"])
            rows.append(PairRow(
                woman_key=row["woman_key"], direction=row["direction"], n_runs=int(row["runs"]),
                first=(row["implant_exam_key"], row["no_implant_exam_key"]) if has_pair else None,
                primary=((row["primary_implant_exam_key"], row["primary_no_implant_exam_key"])
                         if has_pair else None),
                adjacent=row["adjacent"] == "1", moved=row["moved_to_the_same_scale"] == "1",
                in_primary=row["in_primary_comparison"] == "1",
                unit_model_first=row["unit_model"],
                cancer_flag_first=row["prior_breast_cancer"],
                unit_model=row["primary_unit_model"],
                cancer_flag=row["primary_prior_breast_cancer"],
                years_first=_number(row["signed_years"]),
                years_primary=_number(row["primary_signed_years"]),
                marked=None if row["marked"] == "" else row["marked"] == "1"))
    return rows, record, checksum


def read_crop_shares(pairs_dir: str | Path) -> dict[str, float] | None:
    """The mean share the crop removes for each exam, if the pairs folder holds it."""
    path = Path(pairs_dir) / SERVER_ONLY / "crop_shares.csv"
    if not path.is_file():
        return None
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["exam_key"]: float(row["mean_share_removed"])
                for row in csv.DictReader(handle) if row["mean_share_removed"]}


def group_models(models: list[ModelOutputs]) -> dict[str, list[ModelOutputs]]:
    """The pretrained model, and each variant with its seeds in order."""
    groups: dict[str, list[ModelOutputs]] = {}
    for model in models:
        variant = model.name.split(":")[0]
        groups.setdefault(variant, []).append(model)
    if list(groups).count(PRETRAINED) != 1 or len(groups[PRETRAINED]) != 1:
        raise RunStopped("Exactly one model must be named pretrained.")
    for variant, members in groups.items():
        if variant != PRETRAINED and any(":" not in model.name for model in members):
            raise RunStopped("A fine-tuned model is named VARIANT:SEED.")
    return groups


def _stack(values: list) -> np.ndarray:
    """One row per woman and one column per model; an empty list gives no rows."""
    return np.array(values, dtype=float).reshape(len(values), -1) if values else np.empty((0, 1))


def _scores(members: list[ModelOutputs], exam_key: str) -> np.ndarray:
    return np.array([model.exams[exam_key].score for model in members])


def _counts_by_direction(rows: list[PairRow], min_cell: int) -> dict:
    """The women of a line by direction, where the cut by direction is made."""
    counted = Counter(row.direction for row in rows)
    return counts_by_direction({d: counted[d] for d in DIRECTIONS}, min_cell)


#: The record prints every estimate to four places (products round to two places for
#: reading).
PAIRED_PLACES = 4
#: A slope as well: four places, no rounding to significant figures.
SLOPE_FIGURES = None
SHIFT = "shift in score (implant exam minus no-implant exam)"
#: The two-model shift: a fine-tuned
#: model is meant for implant exams only, so a woman's implant exam is scored by the variant and
#: her no-implant exam by the pretrained model. Given for each variant, after the shift with one
#: model scoring both exams.
TWO_MODEL_SHIFT = ("the two-model shift: this variant on the implant exam minus the pretrained "
                   "model on the no-implant exam")
TWO_MODEL_AGAINST = "the two-model shift minus reference category"
AGAINST_REFERENCE = "shift in score minus reference category"
WITH_REFERENCE = "women with a reference at both exams, by direction"
WITH_NUMBER = "women with the number"


def shift_block(rows: list[PairRow], pair_of, years_of, members: list[ModelOutputs],
                baseline: ModelOutputs | None, reference: dict[str, int | None],
                crop: dict[str, float] | None, *, draws: int, seed: int, min_cell: int) -> dict:
    """The shift on one line, for one model or one variant's seeds.

    `pair_of(row)` gives the (implant exam, no-implant exam) the line reads for a woman, and
    `years_of(row)` the signed years between them. Every count is exact;
    a count by direction only where the cut by direction is made.
    """
    by_direction = {d: [row for row in rows if row.direction == d] for d in DIRECTIONS}
    block: dict = {"women, by direction": _counts_by_direction(rows, min_cell)}

    def differences(score_of) -> dict:
        return {d: _stack([score_of(pair_of(row)) for row in by_direction[d]])
                for d in DIRECTIONS}

    against = {LINE_YEARS: {d: [years_of(row) for row in by_direction[d]] for d in DIRECTIONS}}
    if crop is not None:
        against[LINE_CROP] = {
            d: [crop.get(pair_of(row)[0], np.nan) - crop.get(pair_of(row)[1], np.nan)
                for row in by_direction[d]] for d in DIRECTIONS}

    def shift(pair) -> np.ndarray:
        return _scores(members, pair[0]) - _scores(members, pair[1])

    options = {"draws": draws, "seed": seed, "min_women": min_cell,
               "digits": PAIRED_PLACES, "slope_figures": SLOPE_FIGURES}
    block[SHIFT] = paired_estimates(
        differences(shift), DIRECTIONS, against=against, **options)

    with_reference = [row for row in rows if reference.get(pair_of(row)[0]) is not None
                      and reference.get(pair_of(row)[1]) is not None]
    by_direction_ref = {d: [row for row in with_reference if row.direction == d]
                        for d in DIRECTIONS}

    def shift_against_reference(pair) -> np.ndarray:
        return shift(pair) - (reference[pair[0]] - reference[pair[1]])

    block[AGAINST_REFERENCE] = {
        WITH_REFERENCE: counts_by_direction({d: len(by_direction_ref[d]) for d in DIRECTIONS},
                                            min_cell),
        **paired_estimates(
            {d: _stack([shift_against_reference(pair_of(row)) for row in by_direction_ref[d]])
             for d in DIRECTIONS}, DIRECTIONS, **options)}

    if baseline is not None:
        def shift_minus_baseline(pair) -> np.ndarray:
            return np.atleast_1d(shift(pair).mean() - (
                baseline.exams[pair[0]].score - baseline.exams[pair[1]].score))

        block["shift in score, this variant minus the pretrained model"] = paired_estimates(
            differences(shift_minus_baseline), DIRECTIONS, **options)
        # The reference is the same for both models, so it cancels in this difference.
        block["shift in score minus reference category, this variant minus the pretrained "
              "model"] = "the same as the line above: the reference is the same for both"

        # The two-model shift, as the direction-balanced mean with its interval (one value per woman and seed), and the
        # same against the reference, on the same women as the lines above. No line
        # against years or the crop is fitted, so no count of women is added here.
        def two_model(pair) -> np.ndarray:
            return _scores(members, pair[0]) - baseline.exams[pair[1]].score

        block[TWO_MODEL_SHIFT] = paired_estimates(differences(two_model), DIRECTIONS, **options)
        block[TWO_MODEL_AGAINST] = {
            WITH_REFERENCE: "as for the shift minus reference category above",
            **paired_estimates(
                {d: _stack([two_model(pair_of(row))
                            - (reference[pair_of(row)[0]] - reference[pair_of(row)[1]])
                            for row in by_direction_ref[d]]) for d in DIRECTIONS},
                DIRECTIONS, **options)}
    return block


def _move(implant: int, other: int) -> str:
    return "higher" if implant > other else "lower" if implant < other else "the same"


ALL_OF_LINE = "all women of the line"


def move_cells(rows: list[PairRow], pair_of, members: list[ModelOutputs], min_cell: int) -> dict:
    """The cells in which "higher", "the same", and "lower" are given: each apart, exactly. For all women of the line, unless the line
    holds fewer than `min_cell` women (not estimated); by direction, only where the cut by
    direction is made.

    Returns, for all women of the line and for each direction, the list of cells (each a tuple
    of words) or the words that say why nothing is given.
    """
    cells = [(word,) for word in MOVES]
    sizes = Counter(row.direction for row in rows)
    result = {ALL_OF_LINE: cells if len(rows) >= max(min_cell, 1)
              else NOT_ENOUGH.format(n=min_cell)}
    by_direction = (cells if direction_cut_made([sizes[d] for d in DIRECTIONS], min_cell)
                    else NOT_CUT.format(n=min_cell))
    for d in DIRECTIONS:
        result[d] = by_direction
    return result


def _cell_name(cell: tuple) -> str:
    return " or ".join(cell)


def category_block(rows: list[PairRow], pair_of, model: ModelOutputs, cells: dict) -> dict:
    """Predicted category at the implant exam against the no-implant exam, for one model:
    exact. By direction only where the cut is made (`cells`)."""
    table = np.zeros((4, 4), dtype=int)
    moves = {d: Counter() for d in DIRECTIONS}
    for row in rows:
        implant, other = (model.exams[key].predicted for key in pair_of(row))
        table[other - 1, implant - 1] += 1
        moves[row.direction][_move(implant, other)] += 1
    letters = "abcd"
    return {
        "women, by predicted category at the no-implant exam (rows) and at the implant exam":
            {f"no implant: {letters[r]}": {f"implant: {letters[c]}": int(table[r, c])
                                          for c in range(4)} for r in range(4)},
        "women whose predicted category at the implant exam is higher, the same, or lower, "
        "by direction": {d: cells[d] if isinstance(cells[d], str) else {
            _cell_name(cell): sum(moves[d][word] for word in cell) for cell in cells[d]}
            for d in DIRECTIONS},
    }


def category_shares(rows: list[PairRow], pair_of, members: list[ModelOutputs],
                    min_cell: int, cells: dict | None = None) -> dict:
    """The shares taken from the table of predicted categories, as the mean over seeds.

    For a variant: the mean of its seeds, with the lowest and highest beside it. Each share apart; by direction only where the cut is made.
    """
    if cells is None:
        cells = move_cells(rows, pair_of, members, min_cell)
    groups = {ALL_OF_LINE: rows}
    groups.update({d: [row for row in rows if row.direction == d] for d in DIRECTIONS})
    result: dict = {}
    for name, group in groups.items():
        if isinstance(cells[name], str):
            result[name] = cells[name]
            continue
        counts = [Counter(_move(*(model.exams[key].predicted for key in pair_of(row)))
                          for row in group) for model in members]
        result[name] = {}
        for cell in cells[name]:
            shares = [sum(counted[word] for word in cell) / len(group) for counted in counts]
            result[name][_cell_name(cell)] = {"estimate": round(float(np.mean(shares)), 4)}
            if len(members) > 1:
                result[name][_cell_name(cell)]["lowest and highest of the seeds"] = [
                    round(min(shares), 4), round(max(shares), 4)]
    return result


def all_exams_rows(rows: list[PairRow], manifest: Manifest, scored: set[str]) -> dict:
    """For the all-exams analysis: each paired woman's scored implant exams and scored no-implant exams."""
    by_woman = defaultdict(lambda: ([], []))
    paired = {row.woman_key for row in rows}
    for exam in manifest.exams:
        if exam.woman_key in paired and exam.exam_key in scored:
            by_woman[exam.woman_key][0 if exam.implant else 1].append(exam.exam_key)
    return {woman: keys for woman, keys in by_woman.items() if keys[0] and keys[1]}


def agreement_block(exams: list, members: list[ModelOutputs],
                    baseline: ModelOutputs | None, *, draws: int, seed: int,
                    min_cell: int, exact: dict | None = None) -> dict:
    """Agreement with the reference on a list of (woman, exam key, reference category).

    `exact` is that of `agreement_estimates`. Printed exactly.
    """
    if not exams:
        return {"women": 0, "measures": "not given: no exam with an output and a reference"}
    women = sorted({woman for woman, _, _ in exams})
    index = {woman: n for n, woman in enumerate(women)}
    woman = [index[w] for w, _, _ in exams]
    reference = [r for _, _, r in exams]
    predicted = np.array([[model.exams[key].predicted for model in members]
                          for _, key, _ in exams])
    tables = tables_by_woman(woman, reference, predicted, len(women))
    compared = None
    if baseline is not None:
        compared = tables_by_woman(
            woman, reference, np.array([baseline.exams[key].predicted for _, key, _ in exams]),
            len(women))
    return agreement_estimates(tables, compared_with=compared, draws=draws, seed=seed,
                               min_women=min_cell, digits=PAIRED_PLACES, exact=exact)


#: The block beside the main agreement measures, and what the record says about it once.
ADDED_FOR_COMPARISON = "measures added for comparison with other studies"
ABOUT_THE_ADDED = {
    "decided": "on 2026-12-11, after the first results had been seen",
    "the primary measure": "stays the quadratic-weighted kappa, named before any output; the "
                           "verdict words are given for it alone, and an added measure "
                           "carries no word",
    "where": "under agreement with the radiologist's call, on the implant exams and the "
             "no-implant exams of the test women and the exams of the development women",
    "how to read them": "top-2 and top-3 accuracy are high by construction with four categories; "
                        "accuracy, top-k accuracy, and unweighted kappa depend on the mix of "
                        "categories more than the weighted kappas do; kappas of different "
                        "weightings are not compared with each other; a difference whose "
                        "interval excludes zero is an estimate, not a finding",
}


def added_block(exams: list, members: list[ModelOutputs], baseline: ModelOutputs | None, *,
                draws: int, seed: int, min_cell: int) -> dict | str:
    """The measures added for comparison with other studies, on a list of (woman, exam key,
    reference category)."""
    if not exams:
        return "not given: no exam with an output and a reference"
    # The women in the order of `agreement_block`, so that the same seed draws the same women.
    index = {woman: n for n, woman in enumerate(sorted({woman for woman, _, _ in exams}))}
    return added_measures(
        [index[woman] for woman, _, _ in exams], [r for _, _, r in exams],
        [[model.exams[key].probabilities for model in members] for _, key, _ in exams],
        len(index), draws=draws, seed=seed, min_women=min_cell, digits=PAIRED_PLACES,
        compared_with=None if baseline is None else [
            baseline.exams[key].probabilities for _, key, _ in exams])


KAPPA_BETWEEN_PARTS = ("difference in quadratic-weighted kappa, implant exams minus "
                       "no-implant exams of the test women")
LINE_8_AGAINST_REFERENCE = ("shift in score minus reference category (her exams with a "
                            "reference)")
#: What the record holds that the first reading record (2026-12-08) did not; asked for after the
#: first results.
ADDED_AFTER_THE_FIRST_READING = (
    KAPPA_BETWEEN_PARTS + ", under agreement with the radiologist's call",
    SD_BY_DIRECTION + ", on each line",
    LINE_8_AGAINST_REFERENCE + ", on the line of all exams",
)


def kappa_between_parts_block(first: list, second: list, members: list[ModelOutputs], *,
                              draws: int, seed: int, min_cell: int) -> dict | str:
    """The kappa on one list of (woman, exam key, reference category) minus the kappa on
    another, the women of both drawn together."""
    if not first or not second:
        return "not given: no exam with an output and a reference in one of the two parts"
    women = sorted({woman for woman, _, _ in first} | {woman for woman, _, _ in second})
    index = {woman: n for n, woman in enumerate(women)}

    def tables(exams: list) -> np.ndarray:
        return tables_by_woman(
            [index[woman] for woman, _, _ in exams], [r for _, _, r in exams],
            np.array([[model.exams[key].predicted for model in members] for _, key, _ in exams]),
            len(women))

    found = kappa_between_parts(tables(first), tables(second), draws=draws, seed=seed,
                                min_women=min_cell, digits=PAIRED_PLACES)
    if isinstance(found, str):
        return found
    return {"women drawn": "the test women with an exam in either part", **found}


def _kappa_difference(block: dict) -> dict | None:
    """The difference in kappa, this variant minus the pretrained model, with its interval."""
    difference = block.get("minus the model it is compared with", {}).get(
        "quadratic-weighted kappa") if isinstance(block.get("measures"), dict) else None
    if not difference or difference.get("estimate") is None:
        return None
    low, high = difference["interval, 95%"]
    return None if low is None or high is None else difference


def implant_word(difference: dict | None) -> str:
    """The verdict word for a variant, from the implant exams alone."""
    if difference is None:
        return NO_DIFFERENCE
    low, high = difference["interval, 95%"]
    if low > 0:
        return IMPROVED
    if high < 0:
        return LOWER
    return NOT_DETERMINED


def no_implant_word(difference: dict | None) -> str:
    """The word that goes beside it, from exams without an implant.

    It never changes the word from the implant exams.
    """
    if difference is None:
        return NO_DIFFERENCE
    low, high = difference["interval, 95%"]
    if high < 0:
        return FELL
    if low > -NO_FALL_MARGIN:
        return NO_FALL
    return NOT_DETERMINED


def report_sentence(on_implant: str, on_no_implant: str) -> str:
    """The sentence of the analysis plan's table of outcomes for one pair of words."""
    if NO_DIFFERENCE in (on_implant, on_no_implant):
        return "not given: a difference in kappa is not given"
    if on_implant == IMPROVED and on_no_implant == FELL:
        return ("Improved agreement with the radiologist's call on implant exams; on exams "
                "without implants agreement fell, as expected of a model tuned for implant exams")
    first = {IMPROVED: "Improved agreement with the radiologist's call on implant exams",
             LOWER: "Lower agreement with the radiologist's call on implant exams",
             NOT_DETERMINED: "No change in agreement on implant exams could be shown at this "
                             "size"}[on_implant]
    other = {FELL: "; on exams without implants agreement fell",
             NO_FALL: ", with no fall shown on exams without implants",
             NOT_DETERMINED: "; whether agreement fell on exams without implants could not be "
                             "determined at this size"}[on_no_implant]
    return first + other


def k5_words(agreement: dict, exact: dict | None = None) -> dict:
    """The verdict words, with both differences side by side.

    `exact` holds, by part, what `agreement_estimates` put aside before rounding. The words
    are read from those limits, so that printing to four places does not change a word.
    """
    def for_the_word(name: str, difference: dict | None) -> dict | None:
        found = (exact or {}).get(name, {}).get(EXACT_KAPPA_DIFFERENCE)
        if difference is None or found is None or found[1] is None or found[2] is None:
            return difference
        return {"interval, 95%": [found[1], found[2]]}

    implant = _kappa_difference(agreement[IMPLANT_EXAMS])
    word = implant_word(for_the_word(IMPLANT_EXAMS, implant))
    differences = {IMPLANT_EXAMS: {**(implant or {}), "word": word}}
    sentences = {}
    for name in NO_IMPLANT_EXAMS:
        difference = _kappa_difference(agreement[name])
        differences[name] = {**(difference or {}),
                             "word": no_implant_word(for_the_word(name, difference))}
        sentences[f"with the {name}"] = report_sentence(word, differences[name]["word"])
    return {
        KAPPA_DIFFERENCE: differences,
        "the words are read from": "the limits of the interval before rounding; the limits "
                                   "printed here are rounded to four places",
        "margin for no fall shown": NO_FALL_MARGIN,
        REPORT_SAYS: sentences,
        "the rule": "the word for the variant comes from the implant exams alone: improved if "
                    "the interval of the difference in kappa lies wholly above zero, lower if "
                    "wholly below, not determined at this size otherwise. The change on exams "
                    "without an implant is always reported with it and does not change that "
                    "word: fell if its interval lies wholly below zero, no fall shown if its "
                    "lower limit is above the margin, not determined at this size otherwise.",
    }


def read_outputs(
    manifest: Manifest, pairs_dir: str | Path, models: list[ModelOutputs], *,
    seed: int, draws: int = DRAWS, min_cell: int = 5, headline: str = ALL_WOMEN,
) -> dict:
    """The tables of the reading stage. The caller has already checked the order of the run.

    `headline` names the line that is the headline: all women, every original pair
    (decided on 2026-12-08), or the line without the pairs on
    two scales. The lines by unit, cancer flag, date, and runs are parts of the headline.
    """
    rows, pairs_record, _ = read_pairs(pairs_dir)
    groups = group_models(models)
    pretrained = groups[PRETRAINED][0]
    scored = set.intersection(*(set(model.exams) for model in models))
    crop = read_crop_shares(pairs_dir)

    # A woman whose pair holds an exam without an output has no pair here.
    with_pair = [row for row in rows if row.first is not None]
    complete = [row for row in with_pair
                if all(key in scored for key in (*row.first, *row.primary))]
    n_lost = len(with_pair) - len(complete)
    if n_lost >= MAX_WOMEN_LOST:
        raise RunStopped(
            f"{n_lost} paired women have an exam of their pair without an output in one of "
            "the models. That is 5 or more, so nothing was shown: the stage stops before any "
            "output is seen.")

    exam_of = {exam.exam_key: exam for exam in manifest.all_exams}
    reference = {key: None if exam.density_reference is None else exam.density_reference + 1
                 for key, exam in exam_of.items()}

    primary = [row for row in complete if row.in_primary]

    # Exams scored as stored with an image whose grey scale is unclear: marked in the
    # run, and counted here with the paired women they touch.
    paired_women = {row.woman_key for row in rows}
    unclear = {key for key in scored if pretrained.exams[key].grey_scale_unclear
               and key in exam_of and exam_of[key].woman_key in paired_women}
    # The images: exact.
    unclear_block = {
        "scored exams of the paired women with such an image, by implant status": {
            status: sum(1 for key in unclear if exam_of[key].implant_status == status)
            for status in ("implant", "no implant")},
        "paired women with such an exam": len({exam_of[key].woman_key for key in unclear}),
        "of them, women whose pair of the line of all women holds such an exam": sum(
            1 for row in complete if set(row.first) & unclear),
        "what was done": "scored as stored; no image was inverted",
    }

    def first_pair(row): return row.first
    def primary_pair(row): return row.primary
    def first_years(row): return row.years_first
    def primary_years(row): return row.years_primary

    if headline == ALL_WOMEN:
        base, pair_of_base, years_of_base = complete, first_pair, first_years
        def unit_of(row): return row.unit_model_first
        def cancer_flag_of(row): return row.cancer_flag_first
        def is_adjacent(row): return row.adjacent
    else:
        base, pair_of_base, years_of_base = primary, primary_pair, primary_years
        def unit_of(row): return row.unit_model
        def cancer_flag_of(row): return row.cancer_flag
        def is_adjacent(row): return row.adjacent and not row.moved
    different_units = DIFFERENT_UNITS + (HOLDS_TWO_SCALES if headline == ALL_WOMEN else "")
    all_adjacent = all(is_adjacent(row) for row in base)

    def part(name: str, keep) -> tuple:
        return (name, [row for row in base if keep(row)], pair_of_base, years_of_base)

    lines: list[tuple[str, list[PairRow], object, object]] = [
        (ALL_WOMEN, complete, first_pair, first_years),
        (WITHOUT_TWO_SCALES, primary, primary_pair, primary_years),
        part(SAME_UNIT, lambda row: unit_of(row) == SAME),
        part(different_units, lambda row: unit_of(row) == DIFFERENT),
        part(UNIT_NOT_KNOWN, lambda row: unit_of(row) == NOT_KNOWN),
        part(WITHOUT_CANCER_FLAG, lambda row: cancer_flag_of(row) != DIFFERENT),
    ]
    if any(row.marked is not None for row in rows):
        lines.append(part(WITHOUT_DATE_DOUBT, lambda row: not row.marked))
    lines.append(part(WITHOUT_MORE_RUNS, lambda row: row.n_runs <= 2))
    if not all_adjacent:
        lines.append(part(ADJACENT_ONLY, is_adjacent))

    # The number of women on a line, by direction: exact where the cut by direction is made
    #, else the line's total only.
    def women_on(name: str, line_rows: list[PairRow]) -> dict:
        return _counts_by_direction(line_rows, min_cell)


    def per_line(members, baseline):
        result = {}
        for name, line_rows, pair_of, years_of in lines:
            if not line_rows and name == UNIT_NOT_KNOWN:
                continue
            if not line_rows and name not in (ALL_WOMEN, WITHOUT_TWO_SCALES):
                result[name] = {"women, by direction": {"all directions": 0},
                                "estimates": NO_WOMAN}
                continue
            block = shift_block(line_rows, pair_of, years_of, members, baseline, reference, crop,
                                draws=draws, seed=seed, min_cell=min_cell)
            block["women, by direction"] = women_on(name, line_rows)
            result[name] = block

        # Shares of higher, the same, and lower on every line; the table of predicted categories on the headline.
        for name, line_rows, pair_of, _ in lines:
            if name not in result or "estimates" in result[name]:
                continue
            if len(line_rows) < max(min_cell, 1):
                result[name][SHARES] = NOT_ENOUGH.format(n=min_cell)
                continue
            cells = move_cells(line_rows, pair_of, members, min_cell)
            if name == headline:
                result[name]["predicted category"] = {
                    model.name: category_block(line_rows, pair_of, model, cells)
                    for model in members}
            result[name][SHARES] = category_shares(line_rows, pair_of, members, min_cell, cells)
        result[ALL_EXAMS] = all_exams_line(members, baseline)
        return result

    # The all-exams analysis: all exams of each woman. One value per woman: the mean score over her scored
    # implant exams minus the mean over her scored no-implant exams.
    every = all_exams_rows(rows, manifest, scored)
    direction_of = {row.woman_key: row.direction for row in rows}

    def all_exams_line(members, baseline):
        def value(model, woman):
            implant, other = every[woman]
            return (np.mean([model.exams[key].score for key in implant])
                    - np.mean([model.exams[key].score for key in other]))
        women = {d: [w for w in sorted(every) if direction_of[w] == d] for d in DIRECTIONS}
        options = {"draws": draws, "seed": seed, "min_women": min_cell,
                   "digits": PAIRED_PLACES}
        block = {
            "women, by direction": counts_by_direction({d: len(women[d]) for d in DIRECTIONS},
                                                       min_cell),
            "not given on this line": "the line against the signed years and the line against "
                                      "the share the crop removes: a woman has no single pair "
                                      "of exams here",
            "shift in score (mean over her implant exams minus mean over her no-implant exams)":
                paired_estimates(
                    {d: _stack([[value(model, w) for model in members] for w in women[d]])
                     for d in DIRECTIONS}, DIRECTIONS, **options)}
        if baseline is not None:
            block["the same, this variant minus the pretrained model"] = paired_estimates(
                {d: _stack([[np.mean([value(model, w) for model in members])
                             - value(baseline, w)] for w in women[d]]) for d in DIRECTIONS},
                DIRECTIONS, **options)

            # The two-model shift on all exams: the variant over her implant exams minus the
            # pretrained model over her no-implant exams.
            def two_model(model, woman):
                implant, other = every[woman]
                return (np.mean([model.exams[key].score for key in implant])
                        - np.mean([baseline.exams[key].score for key in other]))
            block[TWO_MODEL_SHIFT] = paired_estimates(
                {d: _stack([[two_model(model, w) for model in members] for w in women[d]])
                 for d in DIRECTIONS}, DIRECTIONS, **options)

        # The shift minus the reference (given on every line): over her exams with a
        # reference, the mean of score minus reference category at her implant exams minus the
        # same at her no-implant exams. A woman needs such an exam on each side.
        def with_reference(woman):
            return tuple([key for key in keys if reference.get(key) is not None]
                         for keys in every[woman])

        def against_reference(model, woman):
            implant, other = with_reference(woman)
            return (np.mean([model.exams[key].score - reference[key] for key in implant])
                    - np.mean([model.exams[key].score - reference[key] for key in other]))

        have = {d: [w for w in women[d] if all(with_reference(w))] for d in DIRECTIONS}
        block[LINE_8_AGAINST_REFERENCE] = {
            "women with a reference at an exam of each kind, by direction": counts_by_direction(
                {d: len(have[d]) for d in DIRECTIONS}, min_cell),
            **paired_estimates(
                {d: _stack([[against_reference(model, w) for model in members] for w in have[d]])
                 for d in DIRECTIONS}, DIRECTIONS, **options)}
        if baseline is not None:
            def two_model_against(model, woman):
                implant, other = with_reference(woman)
                return (np.mean([model.exams[key].score - reference[key] for key in implant])
                        - np.mean([baseline.exams[key].score - reference[key] for key in other]))
            block[TWO_MODEL_AGAINST] = {
                "women": "as for the line above",
                **paired_estimates(
                    {d: _stack([[two_model_against(model, w) for model in members]
                                for w in have[d]]) for d in DIRECTIONS}, DIRECTIONS, **options)}
        return block

    # Agreement: exams with an output in every model and a reference.
    def exams_where(condition) -> list:
        return [(exam.woman_key, exam.exam_key, reference[exam.exam_key])
                for exam in manifest.exams
                if exam.exam_key in scored and reference[exam.exam_key] is not None
                and condition(exam)]

    conditions = {
        IMPLANT_EXAMS: lambda exam: exam.set == "test" and exam.implant,
        NO_IMPLANT_EXAMS[0]: lambda exam: exam.set == "test" and not exam.implant,
        NO_IMPLANT_EXAMS[1]: lambda exam: exam.set == "development",
    }
    parts = {name: exams_where(condition) for name, condition in conditions.items()}
    # The second reference: the predicted category at the implant exam against the
    # woman's own reference category at the no-implant exam of her pair.
    own = [(row.woman_key, row.first[0], reference[row.first[1]]) for row in complete
           if reference[row.first[1]] is not None]

    results: dict = {}
    for variant, members in groups.items():
        baseline = None if variant == PRETRAINED else pretrained
        exact: dict = {name: {} for name in parts}
        agreement = {name: agreement_block(exams, members, baseline, draws=draws, seed=seed,
                                           min_cell=min_cell, exact=exact[name])
                     for name, exams in parts.items()}
        for name, exams in parts.items():
            agreement[name][ADDED_FOR_COMPARISON] = added_block(
                exams, members, baseline, draws=draws, seed=seed, min_cell=min_cell)
        agreement["second reference: predicted category at the implant exam against the "
                  "woman's reference category at the no-implant exam of her pair"] = (
            agreement_block(own, members, baseline, draws=draws, seed=seed, min_cell=min_cell))
        agreement[KAPPA_BETWEEN_PARTS] = kappa_between_parts_block(
            parts[IMPLANT_EXAMS], parts[NO_IMPLANT_EXAMS[0]], members, draws=draws, seed=seed,
            min_cell=min_cell)
        block = {
            "seeds": [model.name for model in members] if baseline is not None else None,
            "paired comparison, by line": per_line(members, baseline),
            "agreement with the radiologist's call": agreement,
        }
        if baseline is not None:
            block[K5_WORDS] = k5_words(agreement, exact)
        results[variant] = block

    return {
        "women": {
            "paired women in the pairs file": len(rows),
            "with a pair in the pairs file": len(with_pair),
            "of them, without a pair here because an exam of the pair has no output in one of "
            "the models (no other exam is taken)": n_lost,
            "read on the line of all women, by direction": women_on(ALL_WOMEN, complete),
            "on the line without the pairs on two scales, by direction": women_on(
                WITHOUT_TWO_SCALES, primary),
            "of that line, moved to exams on the same scale": sum(
                1 for row in primary if row.moved),
            "not on that line (they stay on the line of all women)": len(complete) - len(primary),
        },
        "exams with an image whose grey scale is unclear": unclear_block,
        "headline": {
            "line": headline,
            "what it is": (
                "every paired woman with a pair, each original pair, no other "
                "rule applied" if headline == ALL_WOMEN else
                "the pairs whose two exams are on the same scale, after any move to the same scale"),
            "shown beside it": WITHOUT_TWO_SCALES if headline == ALL_WOMEN else ALL_WOMEN,
            "the lines by unit, cancer flag, date, and runs": "are parts of the headline",
            "every pair of the headline is two exams next to each other in exam order":
                all_adjacent,
            "the floor from the yardstick and the interval quoted in text":
                "attach to the headline",
        },
        "the share the crop removes": (
            "read from the pairs folder" if crop is not None
            else "not in the pairs folder: the line against it is not given"),
        "pairs record": {"pairing": pairs_record.get("pairing"),
                         "rules applied to the pairs": pairs_record.get(
                             "rules applied to the pairs")},
        "results, by model": results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True, help="the manifest the pairs were made from")
    parser.add_argument("--pairs", required=True, help="the folder the pairs command wrote")
    parser.add_argument("--yardstick", required=True,
                        help="the folder the yardstick command wrote")
    parser.add_argument("--decision-record", required=True,
                        help="the decision record (a filled-in copy of "
                             "configs/decision/decision-record.template.toml)")
    parser.add_argument("--model", dest="models", action="append", nargs="+", required=True,
                        metavar=("NAME", "RUN"),
                        help="a model's name (pretrained, or VARIANT:SEED) and its inference "
                             "run folders; given once for each model")
    parser.add_argument("--output-dir", required=True, help="a new folder for the record")
    parser.add_argument("--spacing-not-known-accepted", action="store_true",
                        help="go on although 5 or more pairs on the line without the pairs on two scales have a "
                             "spacing that is not known; only once that has been accepted")
    parser.add_argument("--draws", type=int, default=DRAWS,
                        help="draws of the bootstrap (default 10000)")
    parser.add_argument("--min-cell", type=int, default=5,
                        help="a line is cut by direction only where each direction holds N "
                             "women or more, and a measure on fewer than N women is not "
                             "estimated (default 5); every count is printed exactly")
    args = parser.parse_args(argv)
    try:
        record = run_reading(args.manifest, args.pairs, args.yardstick, args.decision_record,
                             {spec[0]: spec[1:] for spec in args.models}, args.output_dir,
                             draws=args.draws, min_cell=args.min_cell,
                             spacing_not_known_accepted=args.spacing_not_known_accepted)
    except (RunStopped, ManifestError) as problem:
        raise SystemExit(str(problem)) from None
    print(json.dumps(record, indent=2))


def run_reading(manifest_path, pairs_dir, yardstick_dir, decision_path, model_runs: dict,
                output_dir, *, draws: int = DRAWS, min_cell: int = 5,
                spacing_not_known_accepted: bool = False) -> dict:
    """Check the order of the run, then read the outputs and write the record.

    Nothing of a model output is read before the yardstick's record and the decision record
    have been found complete and matching.
    """
    output_dir = Path(output_dir)
    if (output_dir / EXPORT).exists():
        raise FileExistsError("The output folder already holds a record. Give a new folder.")
    if PRETRAINED not in model_runs:
        raise RunStopped("One model must be named pretrained.")
    if any(not runs for runs in model_runs.values()):
        raise RunStopped("Each --model needs a name and at least one run folder.")

    # 1. The yardstick's record.
    yardstick_file = Path(yardstick_dir) / EXPORT / "yardstick_record.json"
    try:
        with open(yardstick_file, encoding="utf-8") as handle:
            yardstick_record = json.load(handle)
    except (OSError, ValueError):
        raise RunStopped("The yardstick's record was not found. The paired comparison is not "
                         "shown before the yardstick's number is written down.") from None
    number = yardstick_record.get("yardstick", {}).get("the precision floor", {})
    one_category_check = yardstick_record.get("yardstick", {}).get(CHECK_5) or {}
    if one_category_check.get(ONE_CATEGORY) is not False:
        raise RunStopped(
            "The yardstick's record does not show that the one-category check is passed "
            "(fewer than 90% of the no-implant exams read in one predicted category). The "
            "paired comparison is not shown: the setting is not accepted until it is.")
    if yardstick_record.get("stage") != "yardstick" or number.get("value") is None:
        raise RunStopped("The yardstick's record holds no precision floor. The paired "
                         "comparison is not shown before that number is written down.")

    # 2. The decision record, and the pairs file.
    decision = load_decision_record(
        decision_path, fine_tuned=any(name != PRETRAINED for name in model_runs))
    rows, pairs_record, pairs_checksum = read_pairs(pairs_dir)
    manifest_checksum = sha256_of(manifest_path)
    if pairs_record["manifest"]["file sha256"] != manifest_checksum:
        raise RunStopped("The pairs were made from another manifest than the one given.")
    if pairs_record.get("input setting") is None:
        raise RunStopped("The pairs were not made under an input setting.")
    setting_checksum = pairs_record["input setting"]["file sha256"]
    if (pairs_record.get("pairing", {}).get("the line of spacing not known holds 5 or more women")
            and not spacing_not_known_accepted):
        raise RunStopped(
            "In the pairs file, 5 or more pairs on the line without the pairs on two scales "
            "have a spacing that "
            "is not known. That needs a decision before any output is seen. "
            "Once it has been accepted, give --spacing-not-known-accepted.")

    # 3. Which runs are to be read: their records only, so far.
    identities = {}
    for name, runs in model_runs.items():
        for run in runs:
            try:
                with open(Path(run) / EXPORT / "run_record.json", encoding="utf-8") as handle:
                    run_record = json.load(handle)
            except (OSError, ValueError):
                raise RunStopped(f"A run folder of the model {name} has no readable run "
                                 "record.") from None
            if run_record["input setting"]["file sha256"] != setting_checksum:
                raise RunStopped(f"A run of the model {name} used another input setting than "
                                 "the pairs file.")
            identities[name] = run_record["weights"]["file sha256"]
    if yardstick_record["model"]["weights file sha256"] != identities[PRETRAINED]:
        raise RunStopped("The yardstick was not taken with the pretrained model given here.")
    check_against_files(
        decision, pairs_sha256=pairs_checksum, input_setting_sha256=setting_checksum,
        yardstick_record_sha256=sha256_of(yardstick_file),
        code_commit=code_version()["commit"],
        weights_by_model={name: weights for name, weights in identities.items()
                          if name != PRETRAINED})

    # 4. Only now are outputs read.
    manifest = read_manifest(manifest_path)
    models = [read_model_outputs(name, runs) for name, runs in model_runs.items()]
    not_listed = {model.name: check_against_manifest(model, manifest) for model in models}
    tables = read_outputs(manifest, pairs_dir, models, seed=decision.bootstrap_seed,
                          draws=draws, min_cell=min_cell, headline=decision.headline)
    tables["headline"]["the sentence that goes with it, from the decision "
                       "record"] = decision.headline_sentence
    record = {
        "stage": "reading",
        "written (UTC)": now(),
        "code": code_version(),
        "limitation": models[0].limitation,
        "sentences of limitation in force, from the decision record":
            decision.sentences,
        "what the estimates rest on": ASSUMPTIONS,
        "decision record": decision.as_record(),
        # Only what the reading needs is repeated here. The yardstick's record is printed by
        # its own rules, and a record written before them is not copied.
        "yardstick": {"record sha256": sha256_of(yardstick_file),
                      "the precision floor": {
                          key: value for key, value in number.items()
                          if key == "value" or key == "it is" or key.startswith("floor")},
                      CHECK_5: {ONE_CATEGORY: one_category_check.get(ONE_CATEGORY),
                                "the rest of the check": "in the yardstick's record"}},
        "intervals": {"kind": "bootstrap that draws women; percentile limits; 95%; within "
                              "each direction for the paired comparison",
                      "draws": draws, "seed": decision.bootstrap_seed},
        "minimum women for a cut by direction and for an estimate": min_cell,
        "how it is printed": "every measure and every count it rests on "
                             "exactly, every estimate to four places; a line is cut by "
                             "direction only where each direction holds the minimum, "
                             "and a measure on fewer women is not estimated",
        "added after the first reading (2026-12-08)": list(ADDED_AFTER_THE_FIRST_READING),
        ADDED_FOR_COMPARISON: ABOUT_THE_ADDED,
        "manifest": {"file sha256": manifest_checksum,
                     "outputs whose exam this manifest does not list, by model": not_listed},
        "pairs file": {"file sha256": pairs_checksum},
        "models": {model.name: model.identity() for model in models},
        **tables,
    }
    (output_dir / EXPORT).mkdir(parents=True)
    with open(output_dir / EXPORT / "reading_record.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return record


if __name__ == "__main__":
    main()
