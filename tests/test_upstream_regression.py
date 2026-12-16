"""Regression test: the pretrained CNN still gives the published output on the public sample exam.

The upstream README (commit 334b14d) states the CNN's output for the sample exam under
`third_party/breast_density_classifier/images/`. That exam is public; it is the only real image
this repository's tests ever open.
"""

import numpy as np
import pytest
import torch

from density_finetune.images import VIEWS, load_view, read_image
from density_finetune.model import load_pretrained_cnn, predict_exam
from density_finetune.upstream import pretrained_cnn_weights, upstream_dir

# From the upstream README, "python density_model_torch.py cnn".
PUBLISHED_CNN_OUTPUT = np.array([0.209689, 0.765076, 0.024949, 0.000285853])

# The README prints six significant digits. The tolerance below allows a relative difference of
# one part in a thousand on each probability, which leaves room for a different PyTorch version,
# CPU, or GPU, and is far tighter than any difference between density categories.
RELATIVE_TOLERANCE = 1e-3
ABSOLUTE_TOLERANCE = 1e-6

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA device on this machine"))]


def sample_exam():
    folder = upstream_dir() / "images"
    return {view: load_view(folder / f"{view}.png") for view in VIEWS}


def test_sample_exam_images_are_what_the_notes_say():
    """Four single-channel, 8-bit images of 2600 by 2000 pixels."""
    folder = upstream_dir() / "images"
    for view in VIEWS:
        pixels = read_image(folder / f"{view}.png")
        assert pixels.shape == (2600, 2000), view
        assert pixels.dtype == np.uint8, view


def test_published_weights_load_safely_and_completely():
    """The 2018 weight file loads with weights_only=True and fills every parameter."""
    state = torch.load(pretrained_cnn_weights(), map_location="cpu", weights_only=True)
    model = load_pretrained_cnn("cpu")
    assert set(state) == set(model.state_dict())
    assert not model.training


@pytest.mark.parametrize("device", DEVICES)
def test_sample_exam_gives_published_probabilities(device):
    model = load_pretrained_cnn(device)
    probabilities = predict_exam(model, sample_exam())

    assert probabilities.shape == (4,)
    assert probabilities.sum() == pytest.approx(1.0, abs=1e-5)
    worst = np.max(np.abs(probabilities - PUBLISHED_CNN_OUTPUT) / PUBLISHED_CNN_OUTPUT)
    assert np.allclose(
        probabilities, PUBLISHED_CNN_OUTPUT, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
    ), f"on {device}: got {probabilities}, published {PUBLISHED_CNN_OUTPUT}, worst relative difference {worst:.2e}"
    print(f"\n{device}: worst relative difference from the published output {worst:.2e}")
