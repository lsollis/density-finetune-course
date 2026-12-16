"""Preparing a stored image for the model: flip, crop or pad, standardize.

The upstream code standardizes the image it is given and does nothing else; the caller must
supply images that are already oriented and cut to the input size. This module does that part.
Every choice is a named setting of `Preparation`, none has a default, and the settings are
recorded with each run. This code does not choose their values.

An image that cannot be prepared makes its exam "not scorable", with a reason. The exam is then
counted, not dropped silently. Reasons never contain a key or a path.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from .images import VIEWS, read_image_and_mode, standardize

#: The model's input size: every source read gives 2600 by 2000, and the public sample exam is
#: 2600 high by 2000 wide.
INPUT_HEIGHT = 2600
INPUT_WIDTH = 2000

CROP_HORIZONTAL = ("left", "center", "right")
SMALLER_IMAGE = ("not scorable", "pad")
STANDARDIZE = ("after crop", "before crop")

FILE_NOT_FOUND = "an image file was not found"
CANNOT_BE_READ = "an image file could not be read"
NOT_SINGLE_CHANNEL = "an image is not single-channel"
SMALLER_THAN_INPUT = "an image is smaller than the model's input"
CONSTANT_IMAGE = "an image is constant"
OTHER_IMAGE_MODE = "an image is not in the mode the input setting names"
BRIGHT_BACKGROUND = "an image has a bright background"

#: The ends of the grey scale: a pixel is "dark" at or below this share of the full scale and
#: "bright" at or above one minus this share.
END_OF_SCALE = 0.05
DARK, BRIGHT, UNCLEAR = "dark background", "bright background", "unclear"
#: Added to the marks of an exam that is scored with an image of the unclear class.
UNCLEAR_GREY_SCALE = "an image whose grey scale is unclear"


def ends_of_scale(pixels: np.ndarray, value_bits: int) -> tuple[float, float]:
    """The share of an image's pixels in the lowest and in the highest twentieth of the scale."""
    full = 2 ** value_bits - 1
    return (float((pixels <= END_OF_SCALE * full).mean()),
            float((pixels >= (1 - END_OF_SCALE) * full).mean()))


def grey_scale_class(dark_share: float, bright_share: float) -> str:
    """Which way the grey scale of an image runs, from its two shares.

    Dark background if the dark share is at least twice the bright share; bright background if
    the bright share is at least twice the dark share; unclear otherwise. An image with no
    pixel at either end of the scale is unclear. In a mammogram stored the usual way the air
    around the breast is the large dark area.
    """
    if dark_share == 0 and bright_share == 0:
        return UNCLEAR
    if dark_share >= 2 * bright_share:
        return DARK
    if bright_share >= 2 * dark_share:
        return BRIGHT
    return UNCLEAR


class NotScorable(Exception):
    """An exam cannot be scored. `reason` is one of the constants above."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Preparation:
    """How a stored image becomes the model's input. All four settings must be given.

    flip_views       The views that are mirrored left to right before the crop, for example
                     ("R-CC", "R-MLO"), or () for none.
    crop_horizontal  Which side the crop is taken from when the image is wider than the input:
                     "left", "center", or "right". Vertically the crop is always centered.
    smaller_image    What happens to an image smaller than the input in either direction:
                     "not scorable" (the exam is counted and left out) or "pad" (zeros are added
                     on the side away from the crop side, and equally above and below).
    standardize      Whether the image's mean and standard deviation are taken "after crop"
                     (from the cropped image, as the upstream code does with the image it is
                     given) or "before crop" (from the whole stored image).
    """

    flip_views: tuple[str, ...]
    crop_horizontal: str
    smaller_image: str
    standardize: str
    height: int = INPUT_HEIGHT
    width: int = INPUT_WIDTH

    def __post_init__(self):
        object.__setattr__(self, "flip_views", tuple(self.flip_views))
        unknown = [view for view in self.flip_views if view not in VIEWS]
        if unknown:
            raise ValueError(f"flip_views holds unknown views: {', '.join(unknown)}.")
        for name, allowed in (
            ("crop_horizontal", CROP_HORIZONTAL),
            ("smaller_image", SMALLER_IMAGE),
            ("standardize", STANDARDIZE),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of: {', '.join(allowed)}.")
        if self.height < 1 or self.width < 1:
            raise ValueError("height and width must be positive.")

    @classmethod
    def as_supplied(cls) -> "Preparation":
        """For images that are already oriented and exactly the input size, such as the public
        sample exam: nothing is flipped, and a smaller image is not scorable. On an image of
        exactly the input size this gives what the upstream loader gives."""
        return cls(flip_views=(), crop_horizontal="left", smaller_image="not scorable",
                   standardize="after crop")

    def as_record(self) -> dict:
        """The settings as plain values, for the run record."""
        record = asdict(self)
        record["flip_views"] = list(self.flip_views)
        return record


def _window(length: int, target: int, anchor: str, shift: int = 0) -> tuple[int, int, int]:
    """Where to read from an axis of `length` and where to write in an axis of `target`.

    Returns (read start, read stop, write start). `anchor` is "low", "center", or "high".
    `shift` moves the crop by that many pixels from its usual place, as far as the image allows;
    it does nothing to an image that is not larger than the target.
    """
    spare = abs(length - target)
    offset = {"low": 0, "center": spare // 2, "high": spare}[anchor]
    if length >= target:
        offset = min(max(offset + shift, 0), spare)
        return offset, offset + target, 0
    return 0, length, offset


def _shift_range(length: int, target: int, anchor: str, max_shift: int) -> tuple[int, int]:
    """The smallest and largest shift of the crop along one axis: up to `max_shift` pixels each
    way, limited by the room the image leaves on that side."""
    if length <= target or max_shift <= 0:
        return 0, 0
    spare = length - target
    offset = {"low": 0, "center": spare // 2, "high": spare}[anchor]
    return -min(max_shift, offset), min(max_shift, spare - offset)


_HORIZONTAL_ANCHOR = {"left": "low", "center": "center", "right": "high"}


def draw_shift(rng: np.random.Generator, shape: tuple[int, int], preparation: "Preparation",
               max_shift: int) -> tuple[int, int]:
    """Draw a random shift of the crop (rows, columns) for one image, for training only.

    Each shift is a whole number of pixels, every allowed value equally likely. With the crop
    taken from the left edge the horizontal shift runs from 0 to the smaller of `max_shift` and
    the room on the right; the vertical shift runs up to `max_shift` either way, limited by the
    room above and below. This follows the description of Geras et al. (2017, version 2, p. 4);
    that every value is equally likely is this code's reading, since the paper does not say.
    """
    rows = _shift_range(shape[0], preparation.height, "center", max_shift)
    columns = _shift_range(shape[1], preparation.width,
                           _HORIZONTAL_ANCHOR[preparation.crop_horizontal], max_shift)
    return (int(rng.integers(rows[0], rows[1] + 1)), int(rng.integers(columns[0], columns[1] + 1)))


def prepare_view(pixels: np.ndarray, view: str, preparation: Preparation,
                 shift: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Turn one stored image into the model's input for that view (float32, height by width).

    `shift` (rows, columns) moves the crop from its usual place; it is used in training only.
    """
    if view not in VIEWS:
        raise ValueError(f"Unknown view: {view}.")
    if pixels.ndim != 2:
        raise NotScorable(NOT_SINGLE_CHANNEL)

    image = pixels[:, ::-1] if view in preparation.flip_views else pixels
    height, width = image.shape
    too_small = height < preparation.height or width < preparation.width
    if too_small and preparation.smaller_image == "not scorable":
        raise NotScorable(SMALLER_THAN_INPUT)

    horizontal = _HORIZONTAL_ANCHOR[preparation.crop_horizontal]
    r0, r1, write_row = _window(height, preparation.height, "center", shift[0])
    c0, c1, write_column = _window(width, preparation.width, horizontal, shift[1])
    cut = np.zeros((preparation.height, preparation.width), dtype=image.dtype)
    cut[write_row:write_row + (r1 - r0), write_column:write_column + (c1 - c0)] = image[r0:r1, c0:c1]

    try:
        if preparation.standardize == "after crop":
            return standardize(cut)
        whole = image.astype(np.float32)
        mean, spread = np.mean(whole), np.std(whole)
        if not spread > 0:
            raise ValueError("constant image")
        return (cut.astype(np.float32) - mean) / spread
    except ValueError:
        raise NotScorable(CONSTANT_IMAGE) from None


def load_exam_views(
    image_paths: Mapping[str, Path], preparation: Preparation, image_mode: str | None = None,
    shift_rng: np.random.Generator | None = None, max_shift: int = 0,
    value_bits: int | None = None, marks: set | None = None,
) -> dict[str, np.ndarray]:
    """Read and prepare the four views of one exam, or raise `NotScorable` with the reason.

    If `image_mode` is given (for example "I;16"), a file in another mode makes the exam not
    scorable. This is how a run is kept from reading a different copy of the images than the
    one its input setting names.

    If `shift_rng` is given and `max_shift` is positive, the crop of each image is shifted at
    random (see `draw_shift`). This is for training; scoring never shifts.

    If `value_bits` is given (the bit depth of the pixel values), each stored image is put in
    one of three classes by `grey_scale_class`. An image with a bright background makes the
    exam not scorable; nothing is inverted. An unclear image is prepared as stored, and
    `UNCLEAR_GREY_SCALE` is added to `marks` if a set is given.
    """
    views = {}
    for view in VIEWS:
        path = Path(image_paths[view])
        if not path.is_file():
            raise NotScorable(FILE_NOT_FOUND)
        try:
            pixels, mode = read_image_and_mode(path)
        except ValueError:
            raise NotScorable(NOT_SINGLE_CHANNEL) from None
        except OSError:
            raise NotScorable(CANNOT_BE_READ) from None
        if image_mode is not None and mode != image_mode:
            raise NotScorable(OTHER_IMAGE_MODE)
        if value_bits is not None and pixels.ndim == 2:
            kind = grey_scale_class(*ends_of_scale(pixels, value_bits))
            if kind == BRIGHT:
                raise NotScorable(BRIGHT_BACKGROUND)
            if kind == UNCLEAR and marks is not None:
                marks.add(UNCLEAR_GREY_SCALE)
        shift = (0, 0)
        if shift_rng is not None and max_shift > 0 and pixels.ndim == 2:
            shift = draw_shift(shift_rng, pixels.shape, preparation, max_shift)
        views[view] = prepare_view(pixels, view, preparation, shift)
    return views
