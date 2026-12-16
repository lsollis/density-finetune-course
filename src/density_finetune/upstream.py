"""Access to the unmodified upstream NYU code and weights under third_party/.

The upstream repository is cloned into third_party/ at commit 334b14d (see the README) and is
never edited. Its model
modules are plain scripts that import each other by bare name (`import layers_torch`), so the
upstream folder has to be on `sys.path` for them to load. It is appended, not prepended, so that
its generic module names (`utils`, `models`, `layers`) cannot shadow anything else.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_UPSTREAM_DIR = _REPOSITORY_ROOT / "third_party" / "breast_density_classifier"

#: Set this environment variable if the upstream code is somewhere other than third_party/.
UPSTREAM_DIR_VARIABLE = "DENSITY_FINETUNE_UPSTREAM_DIR"

PRETRAINED_CNN_WEIGHTS = Path("saved_models") / "BreastDensity_BaselineBreastModel" / "model.p"


def upstream_dir() -> Path:
    """Return the folder holding the upstream code, or fail with what to do about it."""
    directory = Path(os.environ.get(UPSTREAM_DIR_VARIABLE, _DEFAULT_UPSTREAM_DIR))
    if not (directory / "models_torch.py").is_file():
        raise FileNotFoundError(
            f"The upstream NYU code was not found in {directory}. "
            "Clone https://github.com/nyukat/breast_density_classifier into "
            "third_party/breast_density_classifier and check out commit 334b14d (see the README), "
            f"or set {UPSTREAM_DIR_VARIABLE}."
        )
    return directory


def pretrained_cnn_weights() -> Path:
    """Return the path of the published PyTorch weights of the multi-view CNN."""
    path = upstream_dir() / PRETRAINED_CNN_WEIGHTS
    if not path.is_file():
        raise FileNotFoundError(f"The pretrained CNN weights were not found at {path}.")
    return path


def import_upstream_models() -> ModuleType:
    """Import the upstream `models_torch` module without editing or copying it."""
    directory = str(upstream_dir())
    if directory not in sys.path:
        sys.path.append(directory)
    # Keep Python from writing __pycache__ into the upstream folder, which must stay untouched.
    write_bytecode_was_off = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        return importlib.import_module("models_torch")
    finally:
        sys.dont_write_bytecode = write_bytecode_was_off
