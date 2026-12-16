"""Reading the model outputs that the inference stage wrote, for the stages that read them.

A model's outputs live in one or more run folders (for example one run on the test women and
one on the development women). They are read from `stays_on_data_machine/predictions.csv`, on
the machine where the data is. Nothing here prints or exports an output.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

from .estimates import predicted_category, score
from .manifest import DENSITY_LETTERS
from .runrecord import RunStopped

SERVER_ONLY = "stays_on_data_machine"
EXPORT = "export"


@dataclass(frozen=True)
class ScoredExam:
    exam_key: str
    woman_key: str
    probabilities: tuple[float, float, float, float]
    score: float            # the mean category under the four probabilities, from 1 to 4
    predicted: int          # the category with the largest probability, from 1 to 4
    grey_scale_unclear: bool


@dataclass(frozen=True)
class ModelOutputs:
    """The outputs of one model (the pretrained one, or one seed of one variant)."""

    name: str
    exams: dict[str, ScoredExam]
    weights_sha256: str
    input_setting: dict
    limitation: str
    manifest_sha256s: tuple[str, ...]
    code_commits: tuple[str, ...]
    n_runs: int
    n_rows_left_out: int    # rows whose four probabilities were not finite or did not sum to 1

    def identity(self) -> dict:
        """What a record says about where these outputs came from. No key, no path, no output."""
        return {
            "inference runs read": self.n_runs,
            "exams with outputs": len(self.exams),
            "rows left out because the four probabilities were not finite or did not sum to 1":
                self.n_rows_left_out,
            "weights file sha256": self.weights_sha256,
            "input setting": {"name": self.input_setting.get("name"),
                              "file sha256": self.input_setting.get("file sha256")},
            "manifest file sha256, by run": list(self.manifest_sha256s),
            "code commit of the inference runs": sorted(set(self.code_commits)),
        }


def check_against_manifest(outputs: "ModelOutputs", manifest) -> int:
    """Stop if an output belongs to another woman in the run than in the manifest.

    Outputs are matched to a manifest by exam key, and a manifest may be a later file than the
    one the run was scored from. This is the check that the two files mean the same exams.
    Returns the number of outputs whose exam the manifest does not list.
    """
    woman_of = {exam.exam_key: exam.woman_key for exam in manifest.all_exams}
    differ = sum(1 for key, scored in outputs.exams.items()
                 if key in woman_of and woman_of[key] != scored.woman_key)
    if differ:
        raise RunStopped(
            f"{differ} output(s) of the model {outputs.name} belong to another woman in the run "
            "than in the manifest given here. The manifest is not the one the run was scored "
            "from, or a later file that changed its keys. Nothing was read further.")
    return sum(1 for key in outputs.exams if key not in woman_of)


def reference_category(letter: str | None) -> int | None:
    """The reference category as a number from 1 (a) to 4 (d), or None for a blank."""
    return DENSITY_LETTERS.index(letter.lower()) + 1 if letter else None


def read_model_outputs(name: str, run_dirs) -> ModelOutputs:
    """Read the outputs of one model from its inference run folders.

    Stops if a run is not a finished inference run, if the runs used different weights or
    input settings, or if an exam was scored in two of them.
    """
    exams: dict[str, ScoredExam] = {}
    weights, settings, limitations, manifests, commits = set(), {}, set(), [], []
    left_out = 0
    run_dirs = [Path(run_dir) for run_dir in run_dirs]
    if not run_dirs:
        raise RunStopped(f"No run folder was given for the model {name}.")
    for run_dir in run_dirs:
        try:
            with open(run_dir / EXPORT / "run_record.json", encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            raise RunStopped(f"A run folder of the model {name} has no readable run record."
                             ) from None
        if record.get("stage") != "inference" or record.get("complete") is not True:
            raise RunStopped(f"A run folder of the model {name} does not hold a finished "
                             "inference run.")
        weights.add(record["weights"]["file sha256"])
        settings[record["input setting"]["file sha256"]] = record["input setting"]
        limitations.add(record.get("limitation"))
        manifests.append(record["manifest"].get("file sha256"))
        commits.append(record["code"]["commit"])
        with open(run_dir / SERVER_ONLY / "predictions.csv", newline="",
                  encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    p = tuple(float(row[f"p_{letter}"]) for letter in DENSITY_LETTERS)
                except ValueError:
                    left_out += 1
                    continue
                if not all(math.isfinite(x) for x in p) or abs(sum(p) - 1.0) > 1e-4:
                    left_out += 1
                    continue
                if row["exam_key"] in exams:
                    raise RunStopped(f"An exam was scored in two run folders of the model {name}.")
                exams[row["exam_key"]] = ScoredExam(
                    exam_key=row["exam_key"], woman_key=row["woman_key"], probabilities=p,
                    score=float(score(p)), predicted=int(predicted_category(p)),
                    grey_scale_unclear=row.get("grey_scale_unclear") == "1")
    if len(weights) > 1:
        raise RunStopped(f"The run folders of the model {name} used different weights.")
    if len(settings) > 1:
        raise RunStopped(f"The run folders of the model {name} used different input settings.")
    return ModelOutputs(
        name=name, exams=exams, weights_sha256=weights.pop(),
        input_setting=next(iter(settings.values())), limitation=limitations.pop(),
        manifest_sha256s=tuple(manifests), code_commits=tuple(commits), n_runs=len(run_dirs),
        n_rows_left_out=left_out)
