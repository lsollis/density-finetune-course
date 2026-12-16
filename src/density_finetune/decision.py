"""The decision record, which the reading stage asks for before it shows any
paired comparison.

The record is a small text file, filled in mostly by pasting from the records the other
stages print (`configs/decision/decision-record.template.toml`). It holds no key, no path, and
no model output. The reading stage stops unless every entry is filled and the checksums in it
match the files the stage reads.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from .config import combined_sha256, sha256_of
from .runrecord import RunStopped

#: The lines the headline may be: the decision record names one.
HEADLINES = ("all women", "without the pairs on two scales")

_REQUIRED = {
    "decision": ("date", "decided_by"),
    "analysis_plan": ("plan_commit",),
    "input_setting": ("name", "file_sha256", "code_commit", "review_note"),
    "pairs_file": ("file_sha256", "women_in_the_headline", "women_moved",
                   "women_without_the_pairs_on_two_scales"),
    "headline": ("line", "sentence"),
    "yardstick": ("precision_floor", "groups", "record_sha256", "one_category_check"),
    "reading_stage": ("code_commit", "bootstrap_seed"),
    "limitations": ("sentences",),
    "statement": ("no_output_seen",),
}


@dataclass(frozen=True)
class DecisionRecord:
    values: dict
    file_sha256: str

    @property
    def bootstrap_seed(self) -> int:
        return self.values["reading_stage"]["bootstrap_seed"]

    @property
    def headline(self) -> str:
        return self.values["headline"]["line"]

    @property
    def headline_sentence(self) -> str:
        return self.values["headline"]["sentence"]

    @property
    def sentences(self) -> list[str]:
        return list(self.values["limitations"]["sentences"])

    def as_record(self) -> dict:
        """The record's contents, as the reading stage copies them into its own record."""
        return {"file sha256": self.file_sha256, **self.values}


def _filled(value) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return bool(value) and all(_filled(item) for item in value)
    return False


def load_decision_record(path: str | Path, fine_tuned: bool = False) -> DecisionRecord:
    """Read the record and check that every entry is filled.

    With `fine_tuned`, the entries for fine-tuned models are required too. Raises `RunStopped`
    naming the entries that are missing or empty.
    """
    path = Path(path)
    try:
        with open(path, "rb") as handle:
            values = tomllib.load(handle)
    except OSError:
        raise RunStopped("The decision record was not found. The paired "
                         "comparison is not shown without it.") from None
    except tomllib.TOMLDecodeError as problem:
        raise RunStopped(f"The decision record cannot be read: {problem}"
                         ) from None

    empty = []
    for table, entries in _REQUIRED.items():
        for entry in entries:
            if not _filled(values.get(table, {}).get(entry)):
                empty.append(f"{table}.{entry}")
    if (_filled(values.get("headline", {}).get("line"))
            and values["headline"]["line"] not in HEADLINES):
        empty.append("headline.line (one of: " + "; ".join(HEADLINES) + ")")
    if not isinstance(values.get("reading_stage", {}).get("bootstrap_seed"), int) or isinstance(
            values.get("reading_stage", {}).get("bootstrap_seed"), bool):
        if "reading_stage.bootstrap_seed" not in empty:
            empty.append("reading_stage.bootstrap_seed (a whole number)")
    if fine_tuned:
        tuned = values.get("fine_tuned", {})
        if not _filled(tuned.get("split_table_sha256")):
            empty.append("fine_tuned.split_table_sha256")
        runs = tuned.get("runs", [])
        if not runs:
            empty.append("fine_tuned.runs (one for each variant and seed)")
        for n, run in enumerate(runs, start=1):
            for entry in ("variant", "seed", "weights_sha256", "training_setting_sha256"):
                if not _filled(run.get(entry)):
                    empty.append(f"fine_tuned.runs, entry {n}: {entry}")
    if empty:
        raise RunStopped("The decision record is not complete. Not filled: "
                         + "; ".join(empty) + ".")
    return DecisionRecord(values=values, file_sha256=sha256_of(path))


def check_against_files(decision: DecisionRecord, *, pairs_sha256: str,
                        input_setting_sha256: str, yardstick_record_sha256: str,
                        code_commit: str, weights_by_model: dict[str, str]) -> None:
    """Stop unless the checksums in the record match what the stage reads.

    `weights_by_model` maps the name of each fine-tuned model ("variant:seed") to the checksum
    of the weights its outputs came from.
    """
    values = decision.values
    wrong = []
    if values["pairs_file"]["file_sha256"] != pairs_sha256:
        wrong.append("the pairs file")
    if values["input_setting"]["file_sha256"] != input_setting_sha256:
        wrong.append("the input setting")
    if values["yardstick"]["record_sha256"] != yardstick_record_sha256:
        wrong.append("the yardstick's record")
    if values["reading_stage"]["code_commit"] != code_commit:
        wrong.append("the code commit of the reading stage")
    runs = values.get("fine_tuned", {}).get("runs", [])
    recorded = {f"{run['variant']}:{run['seed']}": run["weights_sha256"] for run in runs}
    for name, weights in sorted(weights_by_model.items()):
        if recorded.get(name) != weights:
            wrong.append(f"the weights of {name}")
    # An ensemble lists its seeds' weights; they must give its checksum.
    for run in runs:
        members = run.get("member_weights_sha256")
        if members is not None and combined_sha256(members) != run["weights_sha256"]:
            wrong.append(f"the seeds' weights of {run['variant']}:{run['seed']}")
    if wrong:
        raise RunStopped("The decision record does not match what this stage "
                         "reads: " + "; ".join(wrong) + ". Nothing was read or shown.")
