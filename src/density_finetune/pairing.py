"""Which of a woman's exams are compared: her implant exam against her own no-implant exam.

Only the analyses that compare a woman's exams use this module; scoring and training do not, and
a manifest without `exam_order` is still valid.

How the pairs are formed:

- Only exams with images on file count. An exam with no image cannot confirm its implant status,
  so it never makes a woman paired and never starts or breaks a run.
- A paired woman has at least one exam with an implant and one without.
- A run is a woman's consecutive exams, in `exam_order`, with the same implant status.
- Each woman has one primary pair: the last scorable exam of her first run and the first
  scorable exam of her second run. Exams from a third or later run are never used.
- The difference is always the implant exam minus the no-implant exam, and the direction (no
  implant first, or implant first) is kept with every pair.
- A pair is adjacent when its two `exam_order` numbers are consecutive; a gap means an exam in
  between.
- A woman with exams of both implant statuses belongs in the test set (`check_split`).

The pairs follow from the manifest alone, so they are fixed before anything is scored.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from typing import Collection

from .manifest import (ALL_BUT, DUPLICATE_VIEW, Exam, IMPLANT_STATUS, QUARTILES, THE_REST,
                       Manifest, least_known, mask, mask_part, mask_row, quantiles)

NO_IMPLANT_FIRST = "no implant first"
IMPLANT_FIRST = "implant first"
DIRECTIONS = (NO_IMPLANT_FIRST, IMPLANT_FIRST)

NO_SCORABLE_FIRST = "no scorable exam in the first run"
NO_SCORABLE_SECOND = "no scorable exam in the second run"
NO_SCORABLE_BOTH = "no scorable exam in the first run or in the second run"

ADJACENT = "pair adjacent in exam order"
NOT_ADJACENT = "pair not adjacent in exam order"

SAME, DIFFERENT, NOT_KNOWN = "same", "different", "not known"
SPACING_DIFFERS = "the detector spacing differs between the two exams"
CANCER_FLAG_DIFFERS = "the flag for prior breast cancer differs between the two exams"
LEFT_WITHOUT_NOT_MASKED = (
    "women left with no primary pair (never masked; if not 0, the pairs are not written until a decision is made)")


#: Two exams are on the same scale when their spacings agree to within this share.
SAME_SCALE_WITHIN = 0.02

def _one_number(text: str | None) -> float | None:
    """The value as a positive number, or None if it is not one number written in text."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def same_scale(a: str | None, b: str | None, within: float = SAME_SCALE_WITHIN) -> str:
    """Whether two recorded spacings are on the same scale: SAME, DIFFERENT, or NOT_KNOWN.

    A spacing is comparable when it is one number written in text. The two are the same when
    they agree to within `within` of the larger. Anything else at either exam (a blank, the
    word `mixed`, two numbers, other text) is NOT_KNOWN: it is not read as agreement, and such
    pairs are counted on their own line.
    """
    x, y = _one_number(a), _one_number(b)
    if x is None or y is None:
        return NOT_KNOWN
    return SAME if abs(x - y) <= within * max(x, y) else DIFFERENT


class PairingError(ValueError):
    """The pairs cannot be derived from this manifest."""


class SplitError(ValueError):
    """The sets in the manifest break a rule of the split. The message holds counts only."""


@dataclass(frozen=True)
class WomanPairing:
    """What the rules give for one paired woman."""

    woman_key: str
    direction: str
    n_runs: int
    implant_exam: Exam | None       # the implant exam of the primary pair, or None
    no_implant_exam: Exam | None    # the no-implant exam of the primary pair, or None
    adjacent: bool | None
    no_pair_reason: str | None
    scorable_implant_exams: tuple[Exam, ...]      # all of them, for the all-exams analysis
    scorable_no_implant_exams: tuple[Exam, ...]
    # The pair after the move to the same scale, if the pair above joins two scales and the woman has two exams
    # on the same scale; None if the pair did not move.
    moved_implant_exam: Exam | None = None
    moved_no_implant_exam: Exam | None = None
    same_scale_within: float = SAME_SCALE_WITHIN
    cancer_flag_keeps_out: bool = False     # a named setting; off for the class project

    @property
    def has_pair(self) -> bool:
        return self.implant_exam is not None

    @property
    def moved(self) -> bool:
        """Whether the pair was moved to other exams, on the same scale."""
        return self.moved_implant_exam is not None

    @property
    def primary_implant_exam(self) -> Exam | None:
        """The implant exam of the pair the line without the pairs on two scales reads: the moved pair's, if the
        pair was moved, and otherwise the original pair's."""
        return self.moved_implant_exam if self.moved else self.implant_exam

    @property
    def primary_no_implant_exam(self) -> Exam | None:
        return self.moved_no_implant_exam if self.moved else self.no_implant_exam

    def _compare(self, name: str, primary: bool = False) -> str | None:
        if not self.has_pair:
            return None
        implant = self.primary_implant_exam if primary else self.implant_exam
        other = self.primary_no_implant_exam if primary else self.no_implant_exam
        a, b = getattr(implant, name), getattr(other, name)
        if name == "detector_spacing":
            return same_scale(a, b, self.same_scale_within)
        return NOT_KNOWN if a is None or b is None else SAME if a == b else DIFFERENT

    def _years(self, primary: bool) -> float | None:
        if not self.has_pair:
            return None
        a = (self.primary_implant_exam if primary else self.implant_exam).years_from_first_exam
        b = (self.primary_no_implant_exam if primary
             else self.no_implant_exam).years_from_first_exam
        return None if a is None or b is None else round(a - b, 2)

    # The original pair (before any other rule is applied).
    @property
    def unit_model(self) -> str | None:
        """Whether the two exams of the pair are from the same model of unit."""
        return self._compare("unit_model")

    @property
    def detector_spacing(self) -> str | None:
        """Whether the two exams of the pair are on the same scale (see `same_scale`)."""
        return self._compare("detector_spacing")

    @property
    def prior_breast_cancer(self) -> str | None:
        return self._compare("prior_breast_cancer")

    @property
    def signed_years(self) -> float | None:
        """Years from the no-implant exam to the implant exam: positive when the implant exam
        is the later one. None without a pair or without both times."""
        return self._years(primary=False)

    # The pair the line without the pairs on two scales reads (the same unless it moved).
    @property
    def primary_unit_model(self) -> str | None:
        return self._compare("unit_model", primary=True)

    @property
    def primary_detector_spacing(self) -> str | None:
        return self._compare("detector_spacing", primary=True)

    @property
    def primary_prior_breast_cancer(self) -> str | None:
        return self._compare("prior_breast_cancer", primary=True)

    @property
    def primary_signed_years(self) -> float | None:
        return self._years(primary=True)

    @property
    def left_out_of_primary(self) -> tuple[str, ...]:
        """The reasons a pair is not on the line without the pairs on two scales.
        A value that is not known keeps no pair out. A pair that moved to exams on the same
        scale is judged as moved. A difference in the flag for prior breast cancer keeps a pair
        out only if the setting `cancer_flag_keeps_out` is on; the pair is marked either way."""
        reasons = []
        if self.primary_detector_spacing == DIFFERENT:
            reasons.append(SPACING_DIFFERS)
        if self.cancer_flag_keeps_out and self.primary_prior_breast_cancer == DIFFERENT:
            reasons.append(CANCER_FLAG_DIFFERS)
        return tuple(reasons)

    @property
    def in_primary_comparison(self) -> bool:
        return self.has_pair and not self.left_out_of_primary


def derive_pairings(
    manifest: Manifest, scorable_keys: Collection[str] | None = None, *,
    move_to_same_scale: bool = True, same_scale_within: float = SAME_SCALE_WITHIN,
    cancer_flag_keeps_out: bool = False,
) -> list[WomanPairing]:
    """Apply the pairing rules to every paired woman in the manifest.

    `scorable_keys` are the exam keys that can be scored. By default these are the exams with
    one image per view; a stage that has prepared the images passes the smaller set that
    remains.

    The pair is the last scorable exam of the first run and the first scorable exam of the
    second. With `move_to_same_scale`, a pair whose two exams are on
    different scales also gets a moved pair, if the woman has one: among her scorable exams of
    the first two runs, the two on the same scale that skip the fewest exams in all, and on a
    tie the two that skip fewer in the first run. The exams skipped in all are the difference
    of the two `exam_order` numbers, less one, so an exam on record that is not listed counts
    too. A pair with a spacing that is not known does not move. The original pair is
    kept beside the moved one.
    """
    if not manifest.has_exam_order:
        raise PairingError(
            "The manifest has no `exam_order` column, so a woman's exams cannot be put in order."
        )
    if scorable_keys is None:
        scorable_keys = {exam.exam_key for exam in manifest.exams}
    scorable_keys = set(scorable_keys)

    pairings = []
    for woman_key, exams in _seen_exams_by_woman(manifest).items():
        if len({exam.implant for exam in exams}) < 2:
            continue  # not a paired woman
        exams = sorted(exams, key=lambda exam: exam.exam_order)
        runs = [list(run) for _, run in groupby(exams, key=lambda exam: exam.implant)]
        first = [exam for exam in runs[0] if exam.exam_key in scorable_keys]
        second = [exam for exam in runs[1] if exam.exam_key in scorable_keys]

        pair = (first[-1], second[0]) if first and second else None
        if pair:
            reason = None
            adjacent = pair[1].exam_order == pair[0].exam_order + 1
        else:
            adjacent = None
            reason = (NO_SCORABLE_BOTH if not first and not second
                      else NO_SCORABLE_FIRST if not first else NO_SCORABLE_SECOND)
        moved = None
        if (pair and move_to_same_scale and same_scale(
                pair[0].detector_spacing, pair[1].detector_spacing, same_scale_within) == DIFFERENT):
            # Exams skipped in all: the difference of the two `exam_order` numbers, less one.
            # On a tie, the later exam of the first run skips fewer exams in that run.
            candidates = [
                (b.exam_order - a.exam_order - 1, -a.exam_order, a, b)
                for a in first for b in second
                if same_scale(a.detector_spacing, b.detector_spacing, same_scale_within) == SAME]
            if candidates:
                moved = min(candidates, key=lambda candidate: candidate[:2])[2:]
        scorable = [exam for exam in exams if exam.exam_key in scorable_keys]
        pairings.append(WomanPairing(
            woman_key=woman_key,
            direction=IMPLANT_FIRST if runs[0][0].implant else NO_IMPLANT_FIRST,
            n_runs=len(runs),
            implant_exam=next((exam for exam in pair if exam.implant), None) if pair else None,
            no_implant_exam=next((exam for exam in pair if not exam.implant), None) if pair else None,
            adjacent=adjacent,
            no_pair_reason=reason,
            scorable_implant_exams=tuple(exam for exam in scorable if exam.implant),
            scorable_no_implant_exams=tuple(exam for exam in scorable if not exam.implant),
            moved_implant_exam=next(exam for exam in moved if exam.implant) if moved else None,
            moved_no_implant_exam=(next(exam for exam in moved if not exam.implant)
                                   if moved else None),
            same_scale_within=same_scale_within,
            cancer_flag_keeps_out=cancer_flag_keeps_out,
        ))
    return pairings


def _seen_exams_by_woman(manifest: Manifest) -> dict[str, list[Exam]]:
    exams_of_woman: dict[str, list[Exam]] = defaultdict(list)
    for exam in manifest.all_exams:
        if exam.seen:
            exams_of_woman[exam.woman_key].append(exam)
    return exams_of_woman


def paired_woman_keys(manifest: Manifest) -> set[str]:
    """The women with a seen exam of each implant status. Needs no `exam_order`."""
    return {woman for woman, exams in _seen_exams_by_woman(manifest).items()
            if len({exam.implant for exam in exams}) == 2}


def split_report(manifest: Manifest, min_cell: int = 5) -> dict:
    """Where the women with exams of both implant statuses are, by set. In women."""
    paired = paired_woman_keys(manifest)
    set_of_woman = {exam.woman_key: (exam.set or "no set") for exam in manifest.all_exams}
    by_set = Counter(set_of_woman[woman] for woman in paired)
    misplaced = by_set["train"] + by_set["validation"]
    return {
        "women with exams of both implant statuses, by set": {
            name: mask(n, min_cell) for name, n in sorted(by_set.items())},
        "of them, in training or validation": mask(misplaced, min_cell),
        "none of them is in training or validation": misplaced == 0,
    }


def check_split(manifest: Manifest) -> None:
    """Stop if a woman with exams of both implant statuses is in training or validation.

    Such a woman is a test woman: her own exams are what the comparison is made on.
    """
    report = split_report(manifest, min_cell=0)
    if not report["none of them is in training or validation"]:
        raise SplitError(
            f"{report['of them, in training or validation']} woman (women) with exams of both "
            "implant statuses are in training or validation. They belong in the test set."
        )


def pair_moves(manifest: Manifest, not_scorable: Collection[str], min_cell: int = 0) -> dict:
    """What a list of exams that cannot be scored does to the primary pairs. Counts only.

    `not_scorable` holds the keys of exams found not scorable from their images (for example
    an image smaller than the crop). The pairs are derived twice, from the manifest alone and
    with these exams taken out, and each paired woman with such an exam is put in one line:
    her pair moves to another exam of the same run; she is left with no primary pair; her pair
    holds no such exam and stays as it is; or she had no primary pair from the manifest alone.
    The numbers (1) to (3) are those of the analysis plan's rule on smaller images.
    """
    scorable = {exam.exam_key for exam in manifest.exams}
    not_scorable = set(not_scorable) & scorable
    before = {p.woman_key: p for p in derive_pairings(manifest, scorable)}
    after = {p.woman_key: p for p in derive_pairings(manifest, scorable - not_scorable)}
    exams = [exam for exam in manifest.exams
             if exam.exam_key in not_scorable and exam.woman_key in before]

    def keys(pairing: WomanPairing) -> tuple[str, str]:
        return pairing.implant_exam.exam_key, pairing.no_implant_exam.exam_key

    lines: Counter = Counter()
    moved_and_in_primary = 0
    for woman in {exam.woman_key for exam in exams}:
        if not before[woman].has_pair:
            lines["no pair before"] += 1
        elif not after[woman].has_pair:
            lines["left without"] += 1
        elif keys(after[woman]) != keys(before[woman]):
            lines["moved"] += 1
            moved_and_in_primary += after[woman].in_primary_comparison
        else:
            lines["unchanged"] += 1
    by_status = {status: {"exams": 0, "women": set()} for status in IMPLANT_STATUS}
    for exam in exams:
        by_status[exam.implant_status]["exams"] += 1
        by_status[exam.implant_status]["women"].add(exam.woman_key)
    return {
        "such exams of the paired women, by implant status": {
            status: mask(cell["exams"], min_cell) for status, cell in by_status.items()},
        "women with such an exam, by its implant status": {
            status: mask(len(cell["women"]), min_cell) for status, cell in by_status.items()},
        "(1) paired women with any such exam": mask(sum(lines.values()), min_cell),
        "(2) of (1), women whose pair moves to another exam of the same run": mask(
            lines["moved"], min_cell),
        "of (2), women whose pair is on the line without the pairs on two scales after the "
        "move": mask(
            moved_and_in_primary, min_cell),
        "(3) of (1), women left with no primary pair": mask(lines["left without"], min_cell),
        "of (1), women whose pair holds no such exam and stays as it is": mask(
            lines["unchanged"], min_cell),
        "of (1), women with no primary pair from the manifest alone": mask(
            lines["no pair before"], min_cell),
        LEFT_WITHOUT_NOT_MASKED: lines["left without"],
    }


def _exams_per_woman(pairings: list[WomanPairing], count, by_direction_shown: dict,
                     min_cell: int) -> dict:
    """Median and quartiles of a number of exams per paired woman, for all women and by
    direction: no fewest and no most, and a quantile only when enough values lie on each side."""
    result = {"all paired women": quantiles(
        [count(p) for p in pairings], QUARTILES, min_cell, unit="women")}
    result["by direction"] = {}
    for direction in DIRECTIONS:
        values = [count(p) for p in pairings if p.direction == direction]
        shown = by_direction_shown[direction]
        # "The rest" of the two directions is all the women but fewer than the minimum cell.
        known = (least_known(ALL_BUT.format(n=min_cell), len(values), len(pairings), min_cell)
                 if shown == THE_REST else least_known(shown, len(values), len(pairings), min_cell))
        result["by direction"][direction] = quantiles(
            values, QUARTILES, min_cell, unit="women", known=known)
    return result


def pairing_counts(pairings: list[WomanPairing], min_cell: int = 5) -> dict:
    """The counts to return before anything is scored. In women unless the name says exams.

    A count from 1 to `min_cell` - 1 is replaced by the words "fewer than N".
    """
    by_direction = Counter(p.direction for p in pairings)
    with_pair = {direction: Counter() for direction in DIRECTIONS}
    without_pair = {direction: Counter() for direction in DIRECTIONS}
    for p in pairings:
        if p.has_pair:
            with_pair[p.direction][ADJACENT if p.adjacent else NOT_ADJACENT] += 1
        else:
            without_pair[p.direction][p.no_pair_reason] += 1

    def cells(counter: Counter, keys) -> dict:
        return {key: mask(counter[key], min_cell) for key in keys}

    def row(counter: Counter, keys, total: int, total_is_given: bool = True) -> dict:
        """Cells that add up to a total printed beside them: no small count by subtraction."""
        return mask_row({key: counter[key] for key in keys}, total, min_cell, total_is_given)

    n_with_pair = {d: sum(with_pair[d].values()) for d in DIRECTIONS}
    women_by_direction = row(by_direction, DIRECTIONS, len(pairings))
    in_primary = Counter(p.direction for p in pairings if p.in_primary_comparison)

    return {
        "minimum cell size": min_cell,
        "a count given in words": (
            f"a count from 1 to {min_cell - 1} is given as 'fewer than {min_cell}'. A count "
            "that would give such a count by subtraction from a number beside it is given in "
            "words as well: 'all but fewer than', 'all', or 'the rest'" if min_cell > 1
            else "none: every count is printed"),
        "paired women": mask(len(pairings), min_cell),
        "paired women, by direction": women_by_direction,
        "paired women with more than two runs, by direction": cells(
            Counter(p.direction for p in pairings if p.n_runs > 2), DIRECTIONS),
        "paired women with a primary pair, by direction": {
            direction: row(with_pair[direction], (ADJACENT, NOT_ADJACENT), by_direction[direction])
            for direction in DIRECTIONS
        },
        "paired women without a primary pair, by direction and reason": {
            direction: cells(without_pair[direction],
                             (NO_SCORABLE_FIRST, NO_SCORABLE_SECOND, NO_SCORABLE_BOTH))
            for direction in DIRECTIONS
        },
        "the headline": (
            "every paired woman with a pair, the original pair, no other "
            "rule applied. The rules on the scale define the line 'without the "
            "pairs on two scales', which is shown beside it"),
        "pairs on the line without the pairs on two scales, by direction": {
            direction: mask_part(in_primary[direction], n_with_pair[direction], min_cell)
            for direction in DIRECTIONS},
        "pairs moved to other exams of the woman, on the same scale, by direction":
            cells(Counter(p.direction for p in pairings if p.moved), DIRECTIONS),
        "of the pairs moved, on the line without the pairs on two scales, by direction": cells(
            Counter(p.direction for p in pairings if p.moved and p.in_primary_comparison),
            DIRECTIONS),
        "original pairs, by model of unit and direction": {
            direction: row(Counter(p.unit_model for p in pairings
                                   if p.has_pair and p.direction == direction),
                           (SAME, DIFFERENT, NOT_KNOWN), n_with_pair[direction])
            for direction in DIRECTIONS
        },
        "two exams are on the same scale when their spacings agree to within": (
            pairings[0].same_scale_within if pairings else SAME_SCALE_WITHIN),
        "original pairs, by whether the two exams are on the same scale, and direction": {
            direction: row(Counter(p.detector_spacing for p in pairings
                                   if p.has_pair and p.direction == direction),
                           (SAME, DIFFERENT, NOT_KNOWN), n_with_pair[direction])
            for direction in DIRECTIONS
        },
        "pairs on the line without the pairs on two scales with the detector spacing not "
        "known (blank or mixed at either exam), by direction": cells(
            Counter(p.direction for p in pairings
                    if p.in_primary_comparison and p.primary_detector_spacing == NOT_KNOWN),
            DIRECTIONS),
        "a spacing that is not known": (
            "takes no pair off the line without the pairs on two scales, moves no pair, and "
            "is not read as "
            "agreement: such pairs are counted on the line above. If the line holds 5 or more "
            "women, the pipeline stops for a decision before any output is seen"),
        "the line of spacing not known holds 5 or more women": sum(
            1 for p in pairings
            if p.in_primary_comparison and p.primary_detector_spacing == NOT_KNOWN) >= 5,
        "original pairs whose two exams differ in the flag for prior breast cancer, "
        "by direction": cells(
            Counter(p.direction for p in pairings if p.has_pair
                    and p.prior_breast_cancer == DIFFERENT), DIRECTIONS),
        "pairs not on the line without the pairs on two scales, by direction and reason": {
            direction: cells(Counter(reason for p in pairings if p.direction == direction
                                     for reason in p.left_out_of_primary),
                             (SPACING_DIFFERS, CANCER_FLAG_DIFFERS))
            for direction in DIRECTIONS
        },
        "scorable implant exams per paired woman": _exams_per_woman(
            pairings, lambda p: len(p.scorable_implant_exams), women_by_direction, min_cell),
        "scorable no-implant exams per paired woman": _exams_per_woman(
            pairings, lambda p: len(p.scorable_no_implant_exams), women_by_direction, min_cell),
    }


def repeated_view_limit(
    manifest: Manifest, max_share: float = 0.05, max_women: int = 5, min_cell: int = 5
) -> dict:
    """Is leaving out exams with a repeated view rare and even enough?

    Two conditions, both counted before anything is scored:

    - among the paired women's exams with all four views present, exams with a repeated view
      are under `max_share` of implant exams and under `max_share` of no-implant exams. The
      same shares over every exam in the manifest are given beside them for information; they
      do not decide;
    - fewer than `max_women` paired women lose their primary pair because of a repeated view
      (they have no pair, and would have one if their exams with a repeated view only could be
      scored). This part needs `exam_order`; without it, it is reported as not checked.

    `within the limit` is True only if every condition that could be checked holds, and None if
    the second could not be checked. This function reports; the caller decides whether to stop.
    """
    def shares(exams: list[Exam]) -> tuple[dict, list[bool]]:
        cells, holds = {}, []
        for status in IMPLANT_STATUS:
            of_status = [exam for exam in exams if exam.implant_status == status]
            repeated = sum(1 for exam in of_status if exam.not_scorable == DUPLICATE_VIEW)
            four_views = repeated + sum(1 for exam in of_status if exam.not_scorable is None)
            under = (repeated / four_views < max_share) if four_views else True
            holds.append(under)
            cells[status] = {
                "exams with all four views present": mask(four_views, min_cell),
                "of them, with a repeated view": mask(repeated, min_cell),
                "share below the limit": under,
            }
        return cells, holds

    paired = paired_woman_keys(manifest)
    seen = [exam for exam in manifest.all_exams if exam.seen]
    deciding, holds = shares([exam for exam in seen if exam.woman_key in paired])
    report: dict = {
        "limit": {"share of exams, below": max_share, "paired women, fewer than": max_women},
        "exams of paired women, by implant status (these decide)": deciding,
        "all exams in the manifest, by implant status (for information)": shares(seen)[0],
    }

    if manifest.has_exam_order:
        base = {p.woman_key for p in derive_pairings(manifest) if p.has_pair}
        allowed = {exam.exam_key for exam in manifest.all_exams
                   if exam.not_scorable in (None, DUPLICATE_VIEW)}
        would_have = {p.woman_key for p in derive_pairings(manifest, allowed) if p.has_pair}
        lost = len(would_have - base)
        holds.append(lost < max_women)
        report["paired women who lose their primary pair because of a repeated view"] = mask(
            lost, min_cell)
        report["fewer women than the limit"] = lost < max_women
        report["within the limit"] = all(holds)
    else:
        report["paired women who lose their primary pair because of a repeated view"] = (
            "not checked: the manifest has no exam_order column")
        report["within the limit"] = None if all(holds) else False
    return report
