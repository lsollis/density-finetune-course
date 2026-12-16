"""What every run writes next to its outputs, so a table can be traced to what made it:
the code's commit, the environment, and the time. No machine name, user name, or path."""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import PIL
import torch

from . import __version__

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class RunStopped(RuntimeError):
    """A run was stopped before it did its work. The message holds counts only."""


def stop_on_repeated_views(manifest) -> None:
    """Stop if the manifest lists a view more than once in any exam.

    The rule for a repeated view is fixed in advance (the earliest acquired image is used and
    the exam is marked) and is applied where the manifest is made. A run does not choose an
    image itself, and it does not go on with such exams left out without saying so.
    """
    n = manifest.n_exams_with_a_repeated_view
    if n:
        raise RunStopped(
            f"Nothing was done: {n} exam(s) in the manifest list a view more than once. The "
            "rule for a repeated view has not been applied to this manifest. Run the counts "
            "command to see them by implant status.")


def _git(*arguments: str) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(_REPOSITORY_ROOT), *arguments],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def code_version() -> dict:
    """The commit of this repository and whether tracked files differ from it."""
    commit = _git("rev-parse", "HEAD")
    changed = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "package version": __version__,
        "commit": commit or "unknown (not a git checkout, or git not available)",
        "tracked files changed since the commit": None if changed is None else bool(changed),
        "upstream submodule commit": _git("-C", "third_party/breast_density_classifier",
                                          "rev-parse", "HEAD") or "unknown",
    }


def environment(device: torch.device | str | None = None) -> dict:
    record = {
        "python": sys.version.split()[0],
        "operating system": f"{platform.system()} {platform.release()}",
        "torch": torch.__version__,
        "torch CUDA build": torch.version.cuda,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "CUDA available": torch.cuda.is_available(),
    }
    if device is not None:
        device = torch.device(device)
        record["device"] = device.type
        if device.type == "cuda":
            index = device.index if device.index is not None else torch.cuda.current_device()
            record["GPU"] = torch.cuda.get_device_name(index)
            record["GPU memory (GB)"] = round(
                torch.cuda.get_device_properties(index).total_memory / 2**30, 1)
    return record


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
