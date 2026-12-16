"""The inference stage: from a manifest to four probabilities per exam.

    python -m density_finetune.infer --manifest PATH --input-setting FILE --output-dir DIR
                                     [--image-root DIR] [--weights FILE] [--device cpu|cuda]
                                     [--set NAME ...] [--min-cell N]

It writes two folders into the output folder:

    stays_on_data_machine/   predictions.csv (one row per scored exam) and not_scored.csv
                             (the exams left out, with the reason). These hold keys. They are
                             never copied off the machine where the data is.
    export/                  run_record.json: the settings, the code's commit, the environment,
                             and counts. It holds no key, no path, and no model output, and is
                             the only part meant to leave the machine.

Model outputs are not summarized here. That is the evaluation stage's job, measure by measure.
What is printed on the console is the content of the run record: counts only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .config import ConfigError, InputSetting, load_input_setting, sha256_of
from .manifest import DENSITY_LETTERS, IMPLANT_STATUS, Manifest, read_manifest
from .model import load_pretrained_cnn, predict_exam
from .pairing import repeated_view_limit
from .preprocess import UNCLEAR_GREY_SCALE, NotScorable, load_exam_views
from .runrecord import RunStopped, code_version, environment, now, stop_on_repeated_views
from .upstream import pretrained_cnn_weights

PREDICTION_COLUMNS = ("woman_key", "exam_key", "exam_order", "implant", "set",
                      "density_reference", "p_a", "p_b", "p_c", "p_d", "grey_scale_unclear")
SERVER_ONLY = "stays_on_data_machine"
EXPORT = "export"


def run_inference(
    manifest: Manifest,
    input_setting: InputSetting,
    output_dir: str | Path,
    *,
    weights_path: str | Path | None = None,
    device: torch.device | str = "cpu",
    sets: list[str] | None = None,
    min_cell: int = 5,
    manifest_sha256: str | None = None,
    progress_every: int = 100,
) -> dict:
    """Score every scorable exam of the manifest (or of the named sets) and write the outputs.

    Returns the run record. Raises `FileExistsError` if the output folder already holds a run,
    and `RunStopped` if any exam of the manifest lists a view more than once.
    """
    stop_on_repeated_views(manifest)
    output_dir = Path(output_dir)
    server_only, export = output_dir / SERVER_ONLY, output_dir / EXPORT
    if server_only.exists() or export.exists():
        raise FileExistsError("The output folder already holds a run. Give a new folder.")

    record: dict = {
        "stage": "inference",
        "started (UTC)": now(),
        "complete": False,
        "limitation": input_setting.limitation_line,
        "code": code_version(),
        "input setting": input_setting.as_record(),
        "weights": {
            "kind": "pretrained (upstream)" if weights_path is None else "given by --weights",
            "file sha256": sha256_of(weights_path or pretrained_cnn_weights()),
        },
        "manifest": {"file sha256": manifest_sha256, **manifest.counts(min_cell=min_cell)},
        "sets scored": sets or "all exams in the manifest",
        "minimum cell size, for counts that describe the women only": min_cell,
        "repeated views": repeated_view_limit(manifest, min_cell=min_cell),
    }

    wanted = [exam for exam in manifest.exams if sets is None or exam.set in sets]
    record["environment"] = environment(device)
    model = load_pretrained_cnn(device, weights_path)

    server_only.mkdir(parents=True)
    export.mkdir(parents=True)
    other_reasons: dict[str, str] = {}
    n_scored = n_well_formed = 0
    unclear = {status: 0 for status in IMPLANT_STATUS}
    with open(server_only / "predictions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PREDICTION_COLUMNS)
        for index, exam in enumerate(wanted, start=1):
            marks: set = set()
            try:
                views = load_exam_views(exam.image_paths, input_setting.preparation,
                                        input_setting.image_mode,
                                        value_bits=input_setting.value_bits, marks=marks)
            except NotScorable as problem:
                other_reasons[exam.exam_key] = problem.reason
            else:
                probabilities = predict_exam(model, views)
                n_well_formed += bool(np.isfinite(probabilities).all()
                                      and abs(float(probabilities.sum()) - 1.0) < 1e-4)
                writer.writerow([
                    exam.woman_key, exam.exam_key,
                    "" if exam.exam_order is None else exam.exam_order,
                    int(exam.implant), exam.set or "",
                    "" if exam.density_reference is None else DENSITY_LETTERS[exam.density_reference],
                    *(f"{p:.8f}" for p in probabilities),
                    int(UNCLEAR_GREY_SCALE in marks),
                ])
                unclear[exam.implant_status] += UNCLEAR_GREY_SCALE in marks
                handle.flush()
                n_scored += 1
            if progress_every and index % progress_every == 0:
                print(f"{index} of {len(wanted)} exams done", flush=True)

    with open(server_only / "not_scored.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("exam_key", "reason"))
        for exam in manifest.all_exams:
            if exam.not_scorable:
                writer.writerow((exam.exam_key, exam.not_scorable))
            elif exam.exam_key in other_reasons:
                writer.writerow((exam.exam_key, other_reasons[exam.exam_key]))

    # Exams scored and not scored are printed exactly.
    record["counts (exams)"] = {
        "in the manifest": manifest.n_exams,
        "with one image per view, in the sets scored": len(wanted),
        "scored": n_scored,
        "scored, with four finite probabilities that sum to 1": n_well_formed,
        "scored as stored and marked, with an image whose grey scale is unclear, by implant "
        "status": unclear,
        "not scored for a reason found when the images were prepared": len(other_reasons),
    }
    record["scorability"] = manifest.scorability_table(other_reasons, min_cell=min_cell)
    record["finished (UTC)"] = now()
    record["complete"] = True
    with open(export / "run_record.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True, help="the manifest (CSV)")
    parser.add_argument("--input-setting", required=True,
                        help="the input setting (a TOML file under configs/input/)")
    parser.add_argument("--output-dir", required=True, help="a new folder for this run")
    parser.add_argument("--image-root", default=None,
                        help="folder that relative image paths are taken from")
    parser.add_argument("--weights", default=None,
                        help="a weight file to score with; the pretrained weights if not given")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="cpu, cuda, or cuda:N (default: cuda if there is one)")
    parser.add_argument("--set", dest="sets", action="append", default=None,
                        help="score only this set; may be given more than once")
    parser.add_argument("--min-cell", type=int, default=5,
                        help="counts that describe the women from 1 to N-1 are replaced by "
                             "'fewer than N' (default 5); exams are counted exactly")
    args = parser.parse_args(argv)

    manifest = read_manifest(args.manifest, image_root=args.image_root)
    try:
        record = run_inference(
            manifest, load_input_setting(args.input_setting), args.output_dir,
            weights_path=args.weights, device=args.device, sets=args.sets,
            min_cell=args.min_cell, manifest_sha256=sha256_of(args.manifest),
        )
    except (RunStopped, ConfigError) as problem:
        raise SystemExit(str(problem)) from None
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
