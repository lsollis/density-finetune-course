"""The counts that come before any scoring, from the manifest alone.

    python -m density_finetune.counts --manifest PATH [--min-cell N]

It prints the manifest's counts, the table of exams by implant status and by whether they can be
scored, and, if the manifest has `exam_order`, the pairing counts and the check on repeated
views. No image is opened and nothing is scored. The output holds no key and no path.
"""

from __future__ import annotations

import argparse
import json

from .manifest import Manifest, read_manifest
from .pairing import derive_pairings, pairing_counts, repeated_view_limit, split_report


def counts_before_scoring(manifest: Manifest, min_cell: int = 5) -> dict:
    report = {
        "manifest": manifest.counts(min_cell=min_cell),
        "scorability": manifest.scorability_table(min_cell=min_cell),
        "repeated views": repeated_view_limit(manifest, min_cell=min_cell),
        "split": split_report(manifest, min_cell=min_cell),
    }
    if manifest.has_exam_order:
        report["pairing"] = pairing_counts(derive_pairings(manifest), min_cell=min_cell)
    else:
        report["pairing"] = "not derived: the manifest has no exam_order column"
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True, help="the manifest (CSV)")
    parser.add_argument("--spacing-column", default=None, metavar="COLUMN",
                        help="the manifest column the detector spacing is read from "
                             "(default: detector_spacing)")
    parser.add_argument("--min-cell", type=int, default=5,
                        help="counts from 1 to N-1 are replaced by 'fewer than N' (default 5)")
    args = parser.parse_args(argv)
    manifest = read_manifest(args.manifest, spacing_column=args.spacing_column)
    print(json.dumps(counts_before_scoring(manifest, min_cell=args.min_cell), indent=2))


if __name__ == "__main__":
    main()
