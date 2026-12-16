"""Tests of the search for example exams, on made-up exams with made-up
outputs. No model is run and no image is opened.

Eight made-up paired women are the test set (five with no implant first, three with the implant
first); four more women have an implant at both exams and are the validation set. The made-up
outputs are written as four probabilities, so each predicted category is set by hand.
"""

import csv
import json

import pytest

from density_finetune import pairs
from density_finetune.config import sha256_of
from density_finetune.examples import (
    CANDIDATES,
    PAIRED_WOMEN,
    RECORD,
    VALIDATION_WOMEN,
    main,
)
from density_finetune.manifest import read_manifest
from density_finetune.synthetic import make_synthetic_dataset, write_made_up_run

PATTERNS = ["001"] * 5 + ["110"] * 3 + ["11"] * 4
PAIRED = [f"SYN-W{n:04d}" for n in range(1, 9)]
VALIDATION = [f"SYN-W{n:04d}" for n in range(9, 13)]


def one_hot(category):
    """Four probabilities whose largest is at `category`, 1 to 4."""
    p = [0.1, 0.1, 0.1, 0.1]
    p[category - 1] = 0.7
    return tuple(p)


def rewrite(manifest_path, change):
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    change(rows)
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def case(tmp_path):
    manifest_path = make_synthetic_dataset(tmp_path / "data", n_women=12, height=64, width=48,
                                           implant_patterns=PATTERNS)

    def change(rows):
        for row in rows:
            row["set"] = "test" if row["woman_key"] in PAIRED else "validation"
            row["density_reference"] = "b"          # every reference is b (category 2)
            row["implant_one_side"] = "1" if row["woman_key"] == "SYN-W0004" else "0"
    rewrite(manifest_path, change)
    manifest = read_manifest(manifest_path)
    pairs.write_pairs(manifest, tmp_path / "pairs", min_cell=0,
                      manifest_sha256=sha256_of(manifest_path))
    return {"tmp": tmp_path, "manifest": manifest_path, "exams": manifest.exams}


def run(case, name, predicted_of):
    """A made-up inference run: `predicted_of(exam)` gives each exam's predicted category."""
    outputs = {exam.exam_key: one_hot(predicted_of(exam)) for exam in case["exams"]}
    return write_made_up_run(case["tmp"] / name, case["manifest"], outputs, weights=name)


def search(case, output, models, *more, seed=7, min_cell="0"):
    arguments = ["--manifest", str(case["manifest"]), "--pairs", str(case["tmp"] / "pairs"),
                 "--seed", str(seed), "--per-kind", "1", "--output-dir",
                 str(case["tmp"] / output), "--min-cell", min_cell, *more]
    for name, folder in models.items():
        arguments += ["--model", name, str(folder)]
    main(arguments)
    with open(case["tmp"] / output / "stays_on_data_machine" / CANDIDATES, newline="",
              encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    record = json.loads((case["tmp"] / output / "export" / RECORD).read_text(encoding="utf-8"))
    return rows, record


def listed(rows, kind, model="pretrained"):
    return [row for row in rows if row["kind"] == str(kind) and row["model"] == model]


def test_the_four_kinds_and_who_may_be_drawn(case, capsys):
    # Validation implant exams: woman 9 agrees (b), woman 10 is two off (d), women 11 and 12
    # are one off (c) and belong to neither kind. Paired women: 1 to 3 differ between their
    # two exams (c at the implant exam), the others have b at both.
    def predicted(exam):
        if exam.woman_key == "SYN-W0009":
            return 2
        if exam.woman_key == "SYN-W0010":
            return 4
        if exam.woman_key in ("SYN-W0011", "SYN-W0012"):
            return 3
        return 3 if exam.implant and exam.woman_key in PAIRED[:3] else 2

    rows, record = search(case, "search", {"pretrained": run(case, "pretrained", predicted)},
                          "--exclude-column", "implant_one_side")
    assert {row["woman_key"] for row in listed(rows, 1)} == {"SYN-W0009"}
    assert {row["woman_key"] for row in listed(rows, 2)} == {"SYN-W0010"}
    assert all(row["drawn_from"] == VALIDATION_WOMEN for row in listed(rows, 1) + listed(rows, 2))
    assert {row["woman_key"] for row in listed(rows, 3)} == set(PAIRED[:3])
    # Woman 4 is marked in implant_one_side and is not drawn.
    assert {row["woman_key"] for row in listed(rows, 4)} == set(PAIRED[4:])
    # Kinds 3 and 4 show the implant exam first and the no-implant exam second.
    assert all(row["exam_1_implant"] == "1" and row["exam_2_implant"] == "0"
               for row in listed(rows, 3) + listed(rows, 4))
    assert all(row["exam_1_L-CC"] and row["exam_2_R-MLO"] for row in listed(rows, 3))
    # Every validation exam is an implant exam of a validation woman.
    assert record["candidates of each kind, by model"]["kind 1"]["pretrained"] == {
        "drawn from": VALIDATION_WOMEN, "candidates": 2}     # her two implant exams

    # What leaves the server holds no key and no path.
    text = (case["tmp"] / "search" / "export" / RECORD).read_text(encoding="utf-8")
    assert "SYN-W" not in text and str(case["tmp"]) not in text
    printed = capsys.readouterr().out
    assert "SYN-W" not in printed and str(case["tmp"]) not in printed


def test_a_kind_with_no_validation_exam_falls_back_to_the_paired_women(case):
    # No validation exam is two off; paired women 5 and 6 are, at their implant exam (d).
    def predicted(exam):
        if exam.woman_key in VALIDATION:
            return 2
        return 4 if exam.implant and exam.woman_key in ("SYN-W0005", "SYN-W0006") else 2

    rows, record = search(case, "fallback", {"pretrained": run(case, "pretrained", predicted)})
    assert {row["woman_key"] for row in listed(rows, 2)} == {"SYN-W0005", "SYN-W0006"}
    assert {row["drawn_from"] for row in listed(rows, 2)} == {PAIRED_WOMEN}
    assert {row["drawn_from"] for row in listed(rows, 1)} == {VALIDATION_WOMEN}


def test_women_in_a_small_cell_of_the_table_of_predicted_categories_are_not_drawn(case):
    # Three paired women differ (c, b): a cell of 3 women, in words with a minimum cell of 5,
    # so none of them may be drawn. The other five share the cell (b, b) and may.
    def predicted(exam):
        return 3 if exam.implant and exam.woman_key in PAIRED[:3] else 2

    rows, record = search(case, "small", {"pretrained": run(case, "pretrained", predicted)},
                          min_cell="5")
    assert listed(rows, 3) == []
    assert {row["woman_key"] for row in listed(rows, 4)} == set(PAIRED[3:])
    counts = record["candidates of each kind, by model"]
    assert counts["kind 3"]["pretrained"]["candidates"] == 0
    assert counts["kind 4"]["pretrained"]["candidates"] == 5


def test_the_order_is_drawn_from_the_seed(case):
    models = {"pretrained": run(case, "pretrained", lambda exam: 2)}
    first, _ = search(case, "seed-7", models, seed=7)
    again, _ = search(case, "seed-7-again", models, seed=7)
    other, _ = search(case, "seed-8", models, seed=8)

    def order(rows):
        return [row["woman_key"] for row in listed(rows, 4)]
    assert order(first) == order(again)
    assert sorted(order(first)) == sorted(order(other))
    assert order(first) != order(other)
    assert [row["order"] for row in listed(first, 4)] == [str(n) for n in range(1, 9)]


def test_variant_a_has_its_own_lists_of_kinds_1_and_2_only(case):
    models = {"pretrained": run(case, "pretrained", lambda exam: 2),
              "fc:1": run(case, "fc-1", lambda exam: 4 if exam.woman_key == "SYN-W0011" else 2)}
    rows, record = search(case, "two-models", models)
    assert {row["woman_key"] for row in listed(rows, 2, "fc:1")} == {"SYN-W0011"}
    assert listed(rows, 3, "fc:1") == [] and listed(rows, 4, "fc:1") == []
    with pytest.raises(SystemExit, match="already holds a search"):
        search(case, "two-models", models)
    with pytest.raises(SystemExit, match="pretrained model must be given"):
        search(case, "no-pretrained", {"fc:1": models["fc:1"]})
