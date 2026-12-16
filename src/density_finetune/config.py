"""Named configurations, read from TOML files.

An input setting is everything done to a stored image before the model sees it, and which
stored images those are. It is a file with a name, so that a run can record which setting it
used, and so that the setting can be fixed and reviewed before any result is looked at.

Which copy of the images a run reads is part of the setting. The folder's path is given when the
run is started and is never written in a setting file or a run record; the setting names the
source in words (`image_source`) and states the image mode its files have (`image_mode`), which
the run checks on every image it opens.

`value_bits` is the bit depth of the pixel values in those files. With it every image is
checked for which way its grey scale runs; an image with a bright background makes its exam
not scorable.

The setting also carries the line of limitation that goes with every result made from those
images (`limitation`). It must be written out, as a sentence or as an empty text for none, and
every run record repeats it, so that no aggregate table leaves the data machine without it.
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .model import VARIANTS
from .preprocess import Preparation

_INPUT_KEYS = {"name", "image_source", "image_mode", "value_bits", "limitation", "flip_views",
               "crop_horizontal", "smaller_image", "standardize", "height", "width"}
_INPUT_REQUIRED = ("name", "image_source", "image_mode", "value_bits", "limitation",
                   "flip_views", "crop_horizontal", "smaller_image", "standardize")

NO_LIMITATION = "none stated in the input setting"


class ConfigError(ValueError):
    """A configuration file is incomplete or holds something that is not allowed."""


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def combined_sha256(checksums) -> str:
    """One checksum for several weight files (an ensemble): the SHA-256 of
    their checksums, sorted, one to a line. The order the seeds are given in does not change it."""
    return hashlib.sha256("\n".join(sorted(checksums)).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class InputSetting:
    name: str
    image_source: str   # which copy of the images, in words; never a path
    image_mode: str     # the image mode its files have, for example "L" or "I;16"
    preparation: Preparation
    file_sha256: str
    limitation: str = ""   # the line every result from these images carries; "" for none
    value_bits: int = 8    # bit depth of the pixel values: 8, or 12 for 12-bit values in "I;16"

    @property
    def limitation_line(self) -> str:
        """The line as a run record carries it."""
        return self.limitation or NO_LIMITATION

    def as_record(self) -> dict:
        return {"name": self.name, "file sha256": self.file_sha256,
                "image_source": self.image_source, "image_mode": self.image_mode,
                "value_bits": self.value_bits,
                "limitation": self.limitation,
                **self.preparation.as_record()}


def load_input_setting(path: str | Path) -> InputSetting:
    """Read an input setting. Every setting must be written out; nothing is filled in."""
    path = Path(path)
    with open(path, "rb") as handle:
        values = tomllib.load(handle)
    unknown = sorted(set(values) - _INPUT_KEYS)
    if unknown:
        raise ConfigError(f"The input setting has unknown entries: {', '.join(unknown)}.")
    missing = [key for key in _INPUT_REQUIRED if key not in values]
    if missing:
        raise ConfigError(f"The input setting lacks these entries: {', '.join(missing)}.")
    texts = {}
    for key in ("name", "image_source", "image_mode"):
        texts[key] = values.pop(key)
        if not isinstance(texts[key], str) or not texts[key].strip():
            raise ConfigError(f"The input setting's {key} must be a non-empty text.")
    value_bits = values.pop("value_bits")
    if isinstance(value_bits, bool) or not isinstance(value_bits, int) or not 1 <= value_bits <= 16:
        raise ConfigError("The input setting's value_bits must be a whole number from 1 to 16.")
    limitation = values.pop("limitation")
    if not isinstance(limitation, str):
        raise ConfigError("The input setting's limitation must be a text (empty for none).")
    if any(mark in texts["image_source"] for mark in "/\\"):
        raise ConfigError("image_source names the images in words; it must not be a path.")
    name = texts["name"]
    try:
        preparation = Preparation(**values)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"The input setting is not valid: {error}") from None
    return InputSetting(name=name.strip(), image_source=texts["image_source"].strip(),
                        image_mode=texts["image_mode"].strip(), preparation=preparation,
                        file_sha256=sha256_of(path), limitation=" ".join(limitation.split()),
                        value_bits=value_bits)


OPTIMIZERS = ("adam",)
LOSSES = ("cross-entropy",)
CLASS_WEIGHTINGS = ("none", "inverse frequency")
EXAMS_USED = ("implant exams", "all exams")
VALIDATION_CRITERIA = ("quadratic-weighted kappa", "cross-entropy")
LR_SCHEDULES = ("none", "reduce-on-plateau")


@dataclass(frozen=True)
class TrainingSetting:
    """Everything that decides how a fine-tuning run trains. All entries must be written out.

    variant        Which layers are trained: one of `model.VARIANTS`.
    seeds          The seeds named in advance for this variant. A run is started with one of
                   them; a seed not named here is refused.
    optimizer      "adam" (PyTorch's Adam with its other values as shipped; no weight decay).
    learning_rate  The optimizer's learning rate at the start (and throughout, with no schedule).
    batch_size     Exams per step of the optimizer.
    epochs         The largest number of passes over the training exams.
    input_noise_sd Standard deviation of the noise added to every pixel of the standardized
                   input, in training only. 0 for none.
    dropout        Dropout rate after the first fully connected layer, in training only.
    crop_shift_max Largest random shift of the crop, in pixels, in training only. 0 for none.
    loss           "cross-entropy", on the four values before the softmax, against the
                   reference category.
    class_weighting  "none", or "inverse frequency": each exam's loss is multiplied by
                   N / (K * n), with N the training exams used, K the categories present among
                   them, and n the training exams of the exam's own category.
    exams_used     "implant exams" or "all exams": which exams of the training women are
                   trained on, and which exams of the validation women the criterion is taken on.
    validation_criterion  What chooses the checkpoint, on the validation women:
                   "quadratic-weighted kappa" (higher is better) or "cross-entropy" (lower).
    stop_after_epochs_without_improvement  Stop when the criterion has not improved for this
                   many epochs in a row. 0 for never: all `epochs` are run.

    The falling rate. These four entries may be left out; a setting
    without them has no schedule and trains exactly as before they existed.
    lr_schedule    "none", or "reduce-on-plateau": after each epoch from epoch 1 on, the
                   validation cross-entropy is compared with the lowest so far (an improvement
                   is any strictly lower value); on the epoch that makes `lr_patience` + 1 in a
                   row without an improvement the rate is multiplied by `lr_factor` and the
                   count starts again; the rate never goes below `lr_min`. PyTorch's
                   ReduceLROnPlateau with threshold 0 and no cooldown. The checkpoint, the
                   stopping rule, and the cap are not driven by it.
    lr_factor      What the rate is multiplied by at a cut: strictly between 0 and 1 (0.5).
    lr_patience    Epochs in a row without an improvement that are allowed before a cut: a whole
                   number, 0 or more (3).
    lr_min         The floor of the rate: above 0 and not above `learning_rate` (1e-7).
    """

    name: str
    variant: str
    seeds: tuple[int, ...]
    optimizer: str
    learning_rate: float
    batch_size: int
    epochs: int
    input_noise_sd: float
    dropout: float
    crop_shift_max: int
    loss: str
    class_weighting: str
    exams_used: str
    validation_criterion: str
    stop_after_epochs_without_improvement: int
    lr_schedule: str = "none"
    lr_factor: float = 0.5
    lr_patience: int = 3
    lr_min: float = 1e-7
    file_sha256: str = ""

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty text.")
        for name, allowed in (("variant", tuple(VARIANTS)), ("optimizer", OPTIMIZERS),
                              ("loss", LOSSES), ("class_weighting", CLASS_WEIGHTINGS),
                              ("exams_used", EXAMS_USED),
                              ("validation_criterion", VALIDATION_CRITERIA),
                              ("lr_schedule", LR_SCHEDULES)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of: {', '.join(allowed)}.")
        seeds = self.seeds
        if (not isinstance(seeds, (list, tuple)) or not seeds
                or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("seeds must be a list of distinct whole numbers, at least one.")
        object.__setattr__(self, "seeds", tuple(seeds))
        for name in ("batch_size", "epochs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a whole number, at least 1.")
        for name in ("crop_shift_max", "stop_after_epochs_without_improvement", "lr_patience"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a whole number, 0 or more.")
        for name, low, high in (("learning_rate", 0.0, None), ("input_noise_sd", None, None),
                                ("dropout", None, 1.0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number.")
            if value < 0 or (low is not None and value <= low) or (high is not None and value >= high):
                raise ValueError(f"{name} is outside the allowed range.")
        for name in ("lr_factor", "lr_min"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number.")
        if not 0 < self.lr_factor < 1:
            raise ValueError("lr_factor must be strictly between 0 and 1.")
        if self.lr_schedule != "none" and not 0 < self.lr_min <= self.learning_rate:
            raise ValueError("lr_min must be above 0 and not above learning_rate.")

    def as_record(self) -> dict:
        record = {key: getattr(self, key) for key in _TRAINING_KEYS}
        record["lr_schedule"] = self.lr_schedule
        if self.lr_schedule != "none":
            record.update({key: getattr(self, key) for key in _OPTIONAL_TRAINING_KEYS})
        record["seeds"] = list(self.seeds)
        record["variant, in words"] = VARIANTS[self.variant]
        record["file sha256"] = self.file_sha256
        return record


_TRAINING_KEYS = ("name", "variant", "seeds", "optimizer", "learning_rate", "batch_size",
                  "epochs", "input_noise_sd", "dropout", "crop_shift_max", "loss",
                  "class_weighting", "exams_used", "validation_criterion",
                  "stop_after_epochs_without_improvement")
#: Entries that may be left out, with the value a setting without them has.
_OPTIONAL_TRAINING_KEYS = ("lr_schedule", "lr_factor", "lr_patience", "lr_min")


def load_training_setting(path: str | Path) -> TrainingSetting:
    """Read a training setting. Every entry must be written out; nothing is filled in, except
    that the four entries of the falling rate may be left out (no schedule)."""
    path = Path(path)
    with open(path, "rb") as handle:
        values = tomllib.load(handle)
    unknown = sorted(set(values) - set(_TRAINING_KEYS) - set(_OPTIONAL_TRAINING_KEYS))
    if unknown:
        raise ConfigError(f"The training setting has unknown entries: {', '.join(unknown)}.")
    missing = [key for key in _TRAINING_KEYS if key not in values]
    if missing:
        raise ConfigError(f"The training setting lacks these entries: {', '.join(missing)}.")
    given = [key for key in _OPTIONAL_TRAINING_KEYS[1:] if key in values]
    if given and values.get("lr_schedule", "none") == "none":
        raise ConfigError("The training setting gives " + ", ".join(given) + " but no "
                          "lr_schedule: write lr_schedule = \"reduce-on-plateau\", or leave them out.")
    if values.get("lr_schedule", "none") != "none":
        missing = [key for key in _OPTIONAL_TRAINING_KEYS if key not in values]
        if missing:
            raise ConfigError("A setting with a schedule writes out all four entries of it; it "
                              f"lacks: {', '.join(missing)}.")
    try:
        return TrainingSetting(**values, file_sha256=sha256_of(path))
    except (TypeError, ValueError) as error:
        raise ConfigError(f"The training setting is not valid: {error}") from None
