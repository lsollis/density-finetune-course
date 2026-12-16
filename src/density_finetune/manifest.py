"""The manifest: the table that tells the code which image files make up which exam.

One row per image. The columns are described in `docs/manifest.md`. A manifest of real exams
lives only on the machine where the data is; it is never put in git.

Two kinds of problem are kept apart:

- A manifest that contradicts itself (a woman in two sets, an exam with two women, a value that
  is not allowed) stops the run with a `ManifestError`.
- An exam that simply cannot be scored (a view missing, a view listed twice, no image on file)
  does not stop the run and is never dropped silently: it stays in the manifest, marked with
  the reason, and is counted.

An exam with no image on file is listed on one row with a blank `view` and a blank `image_path`.
Nobody could look at such an exam, so its `implant` value is not confirmed by image: it is not a
"seen" exam, and analyses that compare a woman's exams do not use its implant value.

Messages and counts from this module never contain a woman key, an exam key, or a path. They
give counts and row numbers only, so that console output is safe to copy off the data machine.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from .images import VIEWS

REQUIRED_COLUMNS = (
    "woman_key",
    "exam_key",
    "view",
    "image_path",
    "density_reference",
    "set",
    "implant",
)

#: Read and checked when present. `exam_order` is needed only by analyses that compare a woman's
#: exams with each other (see `pairing.py`); scoring and training do not use it.
OPTIONAL_COLUMNS = ("exam_order", "left_out", "unit_model", "detector_spacing",
                    "prior_breast_cancer", "years_from_first_exam")

#: In `unit_model` and `detector_spacing`, a value that says the exam's own images disagree.
#: Like a blank, it is "not known" when two exams are compared.
MIXED = "mixed"

#: Allowed values of `set`. Blank means the woman is in no set (inference only). "development"
#: is for women who are in no training, validation, or test set and are named as such.
SETS = ("train", "validation", "test", "development")

#: Allowed values of `density_reference`, in the order of the model's four outputs:
#: a = almost entirely fatty, b = scattered, c = heterogeneously dense, d = extremely dense.
DENSITY_LETTERS = ("a", "b", "c", "d")

MISSING_VIEW = "a view missing only"
DUPLICATE_VIEW = "a view repeated only"
MISSING_AND_DUPLICATE = "a view missing and a view repeated"
NO_IMAGE = "no image on file"
LEFT_OUT = "left out in the manifest"
OTHER_REASON = "other reason"
SCORABLE = "scorable"

IMPLANT_STATUS = ("implant", "no implant")


class ManifestError(ValueError):
    """The manifest contradicts itself or holds a value that is not allowed."""


def mask(n: int, min_cell: int):
    """A count for output: 1 up to `min_cell` - 1 is replaced by words; 0 stays 0."""
    return n if n == 0 or n >= min_cell else f"fewer than {min_cell}"


ALL_BUT = "all but fewer than {n}"
THE_REST = "the rest"


def mask_part(n: int, total: int, min_cell: int, total_is_given: bool = True):
    """A count that is part of a total printed beside it.

    Like `mask`, and also replaced by words when what is left of the total is 1 up to
    `min_cell` - 1, since the small count would follow by subtraction. If the total itself is
    given only in words (`total_is_given` false), a part equal to it is given as "all".
    """
    if 0 < total - n < min_cell:
        return ALL_BUT.format(n=min_cell)
    if not total_is_given and n == total and n >= min_cell > 0:
        return "all"
    return mask(n, min_cell)


def mask_known(n: int, knowns, min_cell: int):
    """A count that is a part of several counts already known (for example the exams listed and
    the exams that can be scored). In words if it falls 1 up to `min_cell` - 1 short of any."""
    if any(0 < known - n < min_cell for known in knowns):
        return ALL_BUT.format(n=min_cell)
    return mask(n, min_cell)


def is_given(shown) -> bool:
    """Whether a count for output is a number (not words)."""
    return not isinstance(shown, str)


def least_known(shown, n: int, total_least: int, min_cell: int) -> int:
    """The smallest number a printed count leaves possible.

    `shown` is the count `n` as it is printed, as a part of a total whose own smallest possible
    number is `total_least`. A number is itself; "all" is the total; "all but fewer than N"
    is the total less N - 1; any other words leave nothing known.
    """
    if is_given(shown):
        return n
    if shown == "all":
        return total_least
    if shown == ALL_BUT.format(n=min_cell):
        return max(total_least - (min_cell - 1), 0)
    return 0


#: A quantile is printed only when at least `min_cell` values lie
#: at or beyond it on each side. Name -> (percent, how many times the minimum cell it needs):
#: with a minimum cell of 5 the median needs 10 values, the quartiles 20, and the 5th and 95th
#: percentiles 100.
QUANTILES = {
    "5th percentile": (5, 20),
    "lower quartile": (25, 4),
    "median": (50, 2),
    "upper quartile": (75, 4),
    "95th percentile": (95, 20),
}
QUARTILES = ("lower quartile", "median", "upper quartile")
QUANTILE_NOT_GIVEN = "not given: needs {needs} {unit} or more"


def quantiles(values, names, min_cell: int, *, digits: int | None = None,
              known: int | None = None, unit: str = "values", scale: float = 1.0) -> dict:
    """The named quantiles of one value per unit, each given only when enough values lie on each side of it.

    No minimum and no maximum is ever among them: each is one unit's value.
    `known` is the smallest number of values the counts printed beside the quantiles leave
    possible (see `least_known`); the rule is read on it, so that whether a quantile is given
    tells nothing the counts do not. Without it the number of values is used.
    """
    n = len(values) if known is None else min(known, len(values))
    result = {}
    for name in names:
        percent, times = QUANTILES[name]
        needs = times * min_cell
        if not len(values) or n < needs:
            result[name] = QUANTILE_NOT_GIVEN.format(needs=max(needs, 1), unit=unit)
            continue
        value = scale * float(np.percentile(np.asarray(values, dtype=float), percent))
        result[name] = value if digits is None else round(value, digits)
    return result


def mask_row(counts: Mapping, total: int, min_cell: int, total_is_given: bool = True) -> dict:
    """Cells that are parts of one total printed beside them.

    Each cell is masked as in `mask`. If one small count could still be had by subtraction
    (one cell in words and the others adding up to a known total; or no cell in words and 1 up
    to `min_cell` - 1 of the total outside the cells; or a total given only in words that the
    cells would add up to), the largest cell is replaced by the words "the rest". So it is when
    m >= 2 cells are in words and what they leave of a known total, r, is not strictly between
    m and (`min_cell` - 1) m: each would then be 1, or each `min_cell` - 1 (the band test for tables of predicted categories).

    This is for tables that describe the women only; tables of model
    performance and of the images are printed exactly.
    """
    cells = {key: mask(n, min_cell) for key, n in counts.items()}
    small_counts = [n for n in counts.values() if 0 < n < min_cell]
    small, r = len(small_counts), sum(small_counts)
    outside = total - sum(counts.values())
    if ((small == 1 and outside == 0 and total_is_given)
            or (small >= 2 and outside == 0 and total_is_given
                and not small < r < (min_cell - 1) * small)
            or (small == 0 and 0 < outside < min_cell)
            or (small == 0 and outside == 0 and not total_is_given and min_cell > 0)):
        shown = [key for key, n in counts.items() if n >= min_cell and n > 0]
        if shown:
            cells[max(shown, key=lambda key: counts[key])] = THE_REST
    return cells


def exact_but_left_out(counts: Mapping, total: int, min_cell: int,
                       total_is_given: bool = True) -> dict:
    """A row of reasons about the image or the record (exact) that also
    holds the exams the manifest leaves out for a reason it gives, which may be a reason about
    the woman. Exact, unless that count is 1 to `min_cell` - 1: then the row is
    masked as a whole by `mask_row`, so that it does not follow from the other cells."""
    if 0 < counts.get(LEFT_OUT, 0) < min_cell:
        return mask_row(counts, total, min_cell, total_is_given)
    return dict(counts)


def join_small_cells(counts: Mapping, min_cell: int) -> dict:
    """Cells in order (categories a to d), with a cell of 1 up to `min_cell` - 1 joined to a
    neighbor until none is left: the smaller neighbor, and the earlier one on a tie. A joined
    cell is named "a or b". A cell of 0 stays as it is unless a small cell is joined to it.
    """
    groups = [[str(name), int(n)] for name, n in counts.items()]
    while len(groups) > 1:
        small = [i for i, (_, n) in enumerate(groups) if 0 < n < min_cell]
        if not small:
            break
        i = small[0]
        j = min((j for j in (i - 1, i + 1) if 0 <= j < len(groups)),
                key=lambda j: (groups[j][1], j))
        first, second = min(i, j), max(i, j)
        groups[first] = [f"{groups[first][0]} or {groups[second][0]}",
                         groups[first][1] + groups[second][1]]
        del groups[second]
    return {name: n for name, n in groups}


def mask_cells(cells: Mapping, min_cell: int) -> dict:
    return {key: mask(n, min_cell) for key, n in cells.items()}


@dataclass(frozen=True)
class Exam:
    """One exam listed in the manifest.

    `not_scorable` is None when the exam has exactly one image for each of the four views, and
    the reason otherwise. `image_paths` then holds only the views listed exactly once.
    """

    woman_key: str
    exam_key: str
    set: str | None
    implant: bool
    density_reference: int | None  # index into the model's four outputs, or None if not given
    image_paths: dict[str, Path]
    exam_order: int | None = None
    not_scorable: str | None = None
    left_out: str | None = None              # the reason the manifest gives, if it leaves the exam out
    unit_model: str | None = None            # None when blank or when the exam's images disagree
    detector_spacing: str | None = None      # the same
    prior_breast_cancer: bool | None = None
    years_from_first_exam: float | None = None

    @property
    def implant_status(self) -> str:
        return "implant" if self.implant else "no implant"

    @property
    def seen(self) -> bool:
        """False for an exam with no image on file: its implant value is not confirmed."""
        return self.not_scorable != NO_IMAGE


@dataclass
class Manifest:
    all_exams: list[Exam]  # every exam listed, whether it can be scored or not
    n_rows: int
    n_women: int
    has_exam_order: bool = False
    spacing_column: str | None = None  # the column the detector spacing was read from, if any

    @property
    def exams(self) -> list[Exam]:
        """The exams with exactly one image for each of the four views."""
        return [exam for exam in self.all_exams if exam.not_scorable is None]

    @property
    def n_exams(self) -> int:
        return len(self.all_exams)

    @property
    def n_exams_with_a_repeated_view(self) -> int:
        """Exams that list a view more than once. The rule for such an exam (the earliest
        acquired image is used) is applied where the manifest is made, not here; an exam still
        listed with a repeated view has not had the rule applied."""
        return sum(1 for exam in self.all_exams
                   if exam.not_scorable in (DUPLICATE_VIEW, MISSING_AND_DUPLICATE))

    @property
    def not_scorable(self) -> Counter:
        """Reason -> number of exams."""
        return Counter(exam.not_scorable for exam in self.all_exams if exam.not_scorable)

    def scorability_table(
        self, other_reasons: Mapping[str, str] | None = None, min_cell: int = 0
    ) -> dict:
        """Exams by implant status and by whether they can be scored.

        `other_reasons` maps the exam keys of exams that turned out not to be scorable when
        their images were prepared (for example an image smaller than the model's input) to the
        reason. They are counted under "other reason", and by reason in a second table.

        Reasons about the image or the record are printed exactly. The
        exams the manifest leaves out for a reason it gives keep `min_cell`: that reason may be
        about the woman.
        """
        other_reasons = other_reasons or {}
        columns = (SCORABLE, MISSING_VIEW, DUPLICATE_VIEW, MISSING_AND_DUPLICATE, OTHER_REASON,
                   LEFT_OUT)
        table = {status: dict.fromkeys(columns, 0) for status in IMPLANT_STATUS}
        others = {status: Counter() for status in IMPLANT_STATUS}
        no_image = 0
        for exam in self.all_exams:
            if not exam.seen:
                no_image += 1
                continue
            if exam.not_scorable:
                column = exam.not_scorable
            elif exam.exam_key in other_reasons:
                column = OTHER_REASON
                others[exam.implant_status][other_reasons[exam.exam_key]] += 1
            else:
                column = SCORABLE
            table[exam.implant_status][column] += 1
        return {
            "exams, by implant status": {
                status: exact_but_left_out(cells, sum(cells.values()), min_cell)
                for status, cells in table.items()
            },
            "exams with another reason, by implant status and reason": {
                status: dict(cells) for status, cells in others.items()
            },
            "exams with no image on file (not split: their implant status is not confirmed)":
                no_image,
            "exams left out in the manifest, by the reason it gives": mask_cells(
                Counter(exam.left_out for exam in self.all_exams
                        if exam.not_scorable == LEFT_OUT), min_cell),
        }

    def counts(self, min_cell: int = 0) -> dict:
        """Aggregate counts, with the unit in each name. No keys, no paths.

        The exams that can and cannot be scored, by reason, are printed exactly. The counts by
        set, by implant, and by reference category describe the women
       : a count from 1 to `min_cell` - 1 is replaced by the words "fewer than N", and so is
        a count from which such a count would follow by subtraction (`mask_row`).
        """
        women_by_set: dict[str, set] = defaultdict(set)
        exams_by_set: Counter = Counter()
        exams_by_implant: Counter = Counter()
        exams_by_reference: Counter = Counter()
        scorable = self.exams
        for exam in scorable:
            name = exam.set or "no set"
            women_by_set[name].add(exam.woman_key)
            exams_by_set[name] += 1
            exams_by_implant[exam.implant_status] += 1
            reference = (
                "not given" if exam.density_reference is None
                else DENSITY_LETTERS[exam.density_reference]
            )
            exams_by_reference[reference] += 1
        left_out = self.not_scorable.get(LEFT_OUT, 0)
        can_be_scored = (mask_part(len(scorable), self.n_exams, min_cell)
                         if 0 < left_out < min_cell else len(scorable))
        given = is_given(can_be_scored)
        return {
            "rows (images) read": self.n_rows,
            "women in the manifest": self.n_women,
            "exams in the manifest": self.n_exams,
            "exams that can be scored": can_be_scored,
            "exams that cannot be scored, by reason": exact_but_left_out(
                self.not_scorable, self.n_exams - len(scorable), min_cell, given),
            "women with a scorable exam, by set": mask_row(
                {k: len(v) for k, v in women_by_set.items()}, self.n_women, min_cell),
            "scorable exams, by set": mask_row(exams_by_set, len(scorable), min_cell, given),
            "scorable exams, by implant": mask_row(
                exams_by_implant, len(scorable), min_cell, given),
            "scorable exams, by reference category": mask_row(
                exams_by_reference, len(scorable), min_cell, given),
            "the manifest has the exam_order column": self.has_exam_order,
        }


def _rows_text(row_numbers: list[int]) -> str:
    shown = ", ".join(str(n) for n in row_numbers[:5])
    more = "" if len(row_numbers) <= 5 else f" and {len(row_numbers) - 5} more"
    return f"{len(row_numbers)} row(s); file line(s) {shown}{more}"


def _is_whole_number_from_one(text: str) -> bool:
    return text.isascii() and text.isdigit() and int(text) >= 1


def _is_blank_or_number_from_zero(text: str) -> bool:
    if not text:
        return True
    try:
        value = float(text)
    except ValueError:
        return False
    return value >= 0 and value == value and value != float("inf")


def _known(text: str | None) -> str | None:
    """A recorded value, or None for a blank and for the word that says the images disagree."""
    return None if not text or text.lower() == MIXED else text


def read_manifest(path: str | Path, image_root: str | Path | None = None,
                  spacing_column: str | None = None) -> Manifest:
    """Read and check a manifest (a CSV file with a header line).

    Relative image paths are taken from `image_root`, or from the manifest's own folder if
    `image_root` is not given. Whether the image files exist is not checked here.

    `spacing_column` names the column the detector spacing of an exam is read from, in place of
    `detector_spacing`. A column named here must be in the manifest. An exam whose rows differ
    in it is read as `mixed`, which is "not known".
    """
    path = Path(path)
    root = Path(image_root) if image_root is not None else path.parent

    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = [name.strip() for name in (reader.fieldnames or [])]
        missing = [name for name in REQUIRED_COLUMNS if name not in header]
        if missing:
            raise ManifestError(f"The manifest lacks these columns: {', '.join(missing)}.")
        reader.fieldnames = header
        # File line numbers: the header is line 1.
        rows = [(number, {k: (v or "").strip() for k, v in row.items() if k})
                for number, row in enumerate(reader, start=2)]

    if not rows:
        raise ManifestError("The manifest has a header but no rows.")
    has_exam_order = "exam_order" in header
    if spacing_column is not None and spacing_column not in header:
        raise ManifestError(f"The manifest has no column named {spacing_column}.")
    spacing_column = spacing_column or "detector_spacing"
    has_spacing = spacing_column in header

    problems: list[str] = []

    def check(description: str, bad_rows: list[int]) -> None:
        if bad_rows:
            problems.append(f"{description}: {_rows_text(bad_rows)}")

    for column in ("woman_key", "exam_key"):
        check(f"`{column}` is empty", [n for n, row in rows if not row[column]])
    check("`view` and `image_path` must both be filled, or both be blank for an exam with no image",
          [n for n, row in rows if bool(row["view"]) != bool(row["image_path"])])
    check(f"`view` is not blank or one of {', '.join(VIEWS)}",
          [n for n, row in rows if row["view"] and row["view"] not in VIEWS])
    check(f"`set` is not blank or one of {', '.join(SETS)}",
          [n for n, row in rows if row["set"] and row["set"] not in SETS])
    check("`implant` is not 0 or 1",
          [n for n, row in rows if row["implant"] not in ("0", "1")])
    check(f"`density_reference` is not blank or one of {', '.join(DENSITY_LETTERS)}",
          [n for n, row in rows
           if row["density_reference"] and row["density_reference"].lower() not in DENSITY_LETTERS])
    if has_exam_order:
        check("`exam_order` is not a whole number from 1",
              [n for n, row in rows if not _is_whole_number_from_one(row["exam_order"])])
    present = [column for column in OPTIONAL_COLUMNS[1:]
               if column in header and column not in ("detector_spacing", spacing_column)]
    if "prior_breast_cancer" in present:
        check("`prior_breast_cancer` is not blank, 0, or 1",
              [n for n, row in rows if row["prior_breast_cancer"] not in ("", "0", "1")])
    if "years_from_first_exam" in present:
        check("`years_from_first_exam` is not blank or a number from 0",
              [n for n, row in rows if not _is_blank_or_number_from_zero(
                  row["years_from_first_exam"])])

    seen_paths: dict[str, int] = {}
    repeated = []
    for number, row in rows:
        if row["image_path"] in seen_paths:
            repeated.append(number)
        elif row["image_path"]:
            seen_paths[row["image_path"]] = number
    check("the same `image_path` appears on an earlier row", repeated)

    if problems:
        raise ManifestError("The manifest has values that are not allowed. " + "; ".join(problems))

    # Consistency within an exam and within a woman.
    by_exam: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    sets_of_woman: dict[str, set] = defaultdict(set)
    for number, row in rows:
        by_exam[row["exam_key"]].append((number, row))
        sets_of_woman[row["woman_key"]].add(row["set"])

    in_two_sets = sum(1 for sets in sets_of_woman.values() if len(sets) > 1)
    if in_two_sets:
        problems.append(
            f"{in_two_sets} woman (women) appear with more than one value of `set` "
            "(a blank and a set count as two values)"
        )
    within_exam = [
        ("woman_key", "more than one woman"),
        ("implant", "more than one value of `implant`"),
        ("density_reference", "more than one value of `density_reference`"),
    ]
    if has_exam_order:
        within_exam.append(("exam_order", "more than one value of `exam_order`"))
    within_exam += [(column, f"more than one value of `{column}`") for column in present]
    n_bad = sum(1 for exam_rows in by_exam.values()
                if len(exam_rows) > 1 and any(not row["view"] for _, row in exam_rows))
    if n_bad:
        problems.append(f"{n_bad} exam(s) have a row with a blank `view` (no image) and other rows")
    for column, description in within_exam:
        n_bad = sum(
            1 for exam_rows in by_exam.values()
            if len({row[column].lower() for _, row in exam_rows}) > 1
        )
        if n_bad:
            problems.append(f"{n_bad} exam(s) have {description}")

    if has_exam_order and not problems:
        orders_of_woman: dict[str, list[int]] = defaultdict(list)
        for exam_rows in by_exam.values():
            first = exam_rows[0][1]
            orders_of_woman[first["woman_key"]].append(int(first["exam_order"]))
        shared = sum(1 for orders in orders_of_woman.values() if len(set(orders)) < len(orders))
        if shared:
            problems.append(
                f"{shared} woman (women) have two exams with the same value of `exam_order`"
            )

    if problems:
        raise ManifestError("The manifest contradicts itself. " + "; ".join(problems) + ".")

    exams: list[Exam] = []
    for exam_key, exam_rows in by_exam.items():
        listed = Counter(row["view"] for _, row in exam_rows)
        repeated_view = any(n > 1 for n in listed.values())
        missing_view = any(view not in listed for view in VIEWS)
        first = exam_rows[0][1]
        optional = {column: first[column] for column in present}
        if has_spacing:
            spacings = {row[spacing_column] for _, row in exam_rows}
            optional["detector_spacing"] = spacings.pop() if len(spacings) == 1 else MIXED
        if "" in listed:
            reason = NO_IMAGE
        elif optional.get("left_out"):
            reason = LEFT_OUT
        elif repeated_view and missing_view:
            reason = MISSING_AND_DUPLICATE
        elif repeated_view:
            reason = DUPLICATE_VIEW
        elif missing_view:
            reason = MISSING_VIEW
        else:
            reason = None
        reference = first["density_reference"].lower()
        exams.append(Exam(
            woman_key=first["woman_key"],
            exam_key=exam_key,
            set=first["set"] or None,
            implant=first["implant"] == "1",
            density_reference=DENSITY_LETTERS.index(reference) if reference else None,
            image_paths={
                row["view"]: (root / row["image_path"])
                for _, row in exam_rows if row["view"] and listed[row["view"]] == 1
            },
            exam_order=int(first["exam_order"]) if has_exam_order else None,
            not_scorable=reason,
            left_out=optional.get("left_out") or None,
            unit_model=_known(optional.get("unit_model")),
            detector_spacing=_known(optional.get("detector_spacing")),
            prior_breast_cancer=({"1": True, "0": False}.get(optional.get("prior_breast_cancer"))),
            years_from_first_exam=(float(optional["years_from_first_exam"])
                                   if optional.get("years_from_first_exam") else None),
        ))

    return Manifest(
        all_exams=exams,
        n_rows=len(rows),
        n_women=len(sets_of_woman),
        has_exam_order=has_exam_order,
        spacing_column=spacing_column if has_spacing else None,
    )
