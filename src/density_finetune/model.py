"""The pretrained multi-view CNN (upstream `BaselineBreastModel`), loaded for inference."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from .images import exam_to_tensors
from .upstream import import_upstream_models, pretrained_cnn_weights

#: The model's four outputs, in order (BI-RADS density categories).
CATEGORIES = (
    "almost entirely fatty",
    "scattered areas of fibroglandular density",
    "heterogeneously dense",
    "extremely dense",
)


#: Which layers a fine-tuning run trains. The names are what a training setting writes.
VARIANTS = {
    "fc": "the two fully connected layers",
    "conv5-and-fc": "the last convolution sequence (conv5a, conv5b, conv5c) and the two fully "
                    "connected layers",
    "all": "all layers",
}


def load_pretrained_cnn(
    device: torch.device | str = "cpu", weights_path: str | Path | None = None,
    dropout: float = 0.0,
) -> torch.nn.Module:
    """Build the upstream CNN and load weights into it, ready for inference.

    The weights are read with `weights_only=True`, so a weight file can never run code when it
    is loaded. Loading is strict: every tensor in the file must match a parameter of the model.

    The model is returned in evaluation mode, in which dropout does nothing, as in the upstream
    inference script. `dropout` is the rate applied after the first fully connected layer once
    the model is put in training mode. The upstream input-noise layer is always built with no
    noise, because it adds its noise in evaluation mode too; training adds the noise itself
    (see `train.py`).
    """
    device = torch.device(device)
    path = Path(weights_path) if weights_path is not None else pretrained_cnn_weights()

    models = import_upstream_models()
    model = models.BaselineBreastModel(device, nodropout_probability=1.0 - dropout,
                                       gaussian_noise_std=0.0)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def predict_exam(model: torch.nn.Module, views: Mapping[str, np.ndarray]) -> np.ndarray:
    """Score one exam. `views` maps each of the four views to its standardized image.

    Returns the four category probabilities, in the order of `CATEGORIES`.
    """
    device = next(model.parameters()).device
    probabilities = model(exam_to_tensors(views, device))
    return probabilities[0].cpu().numpy()


def forward_logits(model: torch.nn.Module, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Run the model and return the four values before the softmax, one row per exam.

    The upstream `forward` ends with the softmax and returns probabilities only. The values
    before it are taken from the last fully connected layer as the untouched upstream `forward`
    runs, so no upstream code is copied or edited. Gradients flow through the result.
    """
    captured: list[torch.Tensor] = []
    handle = model.fc2.register_forward_hook(lambda module, inputs, output: captured.append(output))
    try:
        model(tensors)
    finally:
        handle.remove()
    return captured[0]


def select_trainable(model: torch.nn.Module, variant: str) -> list[str]:
    """Mark the layers of `variant` as trained and every other layer as fixed.

    Returns the names of the trained tensors, in the model's own order.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of: {', '.join(VARIANTS)}.")
    trained = {id(p) for layer in (model.fc1, model.fc2) for p in layer.parameters()}
    if variant == "conv5-and-fc":
        for key in ("conv5a", "conv5b", "conv5c"):
            trained |= {id(p) for p in model.conv_layer_dict[key].parameters()}
    names = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(variant == "all" or id(parameter) in trained)
        if parameter.requires_grad:
            names.append(name)
    return names
