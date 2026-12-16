"""Reading one mammography view and bringing it to the model's input.

This reproduces what the upstream loader does (`utils.load_images` and
`utils.normalize_single_image` in the NYU repository, BSD 2-Clause, copyright the NYU authors):
read the file, convert to 32-bit float, subtract the image's own mean, divide by its own standard
deviation. The upstream loader cannot be used as it is because it calls `scipy.misc.imread`, which
current SciPy no longer has.

Nothing else is done here. Resizing, orientation, and bit depth for other image sources are not
decided yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from PIL import Image

#: The four views of an exam, in the order the model concatenates their features.
VIEWS = ("L-CC", "R-CC", "L-MLO", "R-MLO")


def read_image_and_mode(path: str | Path) -> tuple[np.ndarray, str]:
    """Read a single-channel image file as stored, without scaling.

    Returns a 2-D array and the file's image mode ("L" for 8-bit, "I;16" for 16-bit).
    """
    with Image.open(path) as image:
        mode = image.mode
        pixels = np.array(image)
    if pixels.ndim != 2:
        raise ValueError(
            f"Expected a single-channel image, got an array of shape {pixels.shape} "
            f"(file name withheld; mode {mode})."
        )
    return pixels, mode


def read_image(path: str | Path) -> np.ndarray:
    """Read a single-channel image file as stored, without scaling. Returns a 2-D array."""
    return read_image_and_mode(path)[0]


def standardize(pixels: np.ndarray) -> np.ndarray:
    """Return the image as float32 with its own mean subtracted and divided by its own SD."""
    image = pixels.astype(np.float32)
    image -= np.mean(image)
    spread = np.std(image)
    if not spread > 0:
        raise ValueError("The image is constant, so it cannot be standardized.")
    image /= spread
    return image


def load_view(path: str | Path) -> np.ndarray:
    """Read one view and standardize it as the upstream loader does. Returns (height, width)."""
    return standardize(read_image(path))


def exam_to_tensors(
    views: Mapping[str, np.ndarray], device: torch.device | str = "cpu"
) -> dict[str, torch.Tensor]:
    """Turn the four standardized views of one exam into the model's input: a dict of tensors
    of shape (1, 1, height, width)."""
    missing = [view for view in VIEWS if view not in views]
    if missing:
        raise KeyError(f"The exam lacks these views: {', '.join(missing)}.")
    return {
        view: torch.from_numpy(np.ascontiguousarray(views[view]))[None, None].to(device)
        for view in VIEWS
    }
