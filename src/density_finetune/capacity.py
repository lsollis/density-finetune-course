"""How much memory and time one training step takes on this machine, on made-up input.

    python -m density_finetune.capacity [--device cuda:0] [--height 2600] [--width 2000]
                                        [--exams-per-forward 1 2 4] [--steps 3]

For each variant and each number of exams per forward pass, it runs a few training steps on
random numbers of the model's input size and prints the largest GPU memory in use and the
seconds per exam. No image is read and no data is needed, so it can be run at any time. Use it
to choose `--exams-per-forward` for the training stage.
"""

from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from .images import VIEWS
from .model import VARIANTS, forward_logits, load_pretrained_cnn, select_trainable
from .preprocess import INPUT_HEIGHT, INPUT_WIDTH
from .runrecord import environment


def measure(device: torch.device | str = "cpu", height: int = INPUT_HEIGHT,
            width: int = INPUT_WIDTH, exams_per_forward=(1, 2, 4), steps: int = 3,
            variants=tuple(VARIANTS)) -> dict:
    device = torch.device(device)
    report: dict = {"input": f"{height} high by {width} wide, four views, random numbers",
                    "environment": environment(device), "steps timed": steps, "results": []}
    for variant in variants:
        for n in exams_per_forward:
            entry = {"variant": variant, "exams per forward pass": n}
            model = optimizer = None
            try:
                model = load_pretrained_cnn(device, dropout=0.2)
                select_trainable(model, variant)
                model.train()
                optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                             lr=1e-5)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                seconds = []
                for step in range(steps + 1):          # the first step is not timed
                    tensors = {view: torch.randn(n, 1, height, width, device=device)
                               for view in VIEWS}
                    labels = torch.randint(0, 4, (n,), device=device)
                    began = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    F.cross_entropy(forward_logits(model, tensors), labels).backward()
                    optimizer.step()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    if step:
                        seconds.append(time.perf_counter() - began)
                entry["seconds per exam"] = round(sum(seconds) / len(seconds) / n, 3)
                if device.type == "cuda":
                    entry["largest GPU memory in use (GB)"] = round(
                        torch.cuda.max_memory_allocated(device) / 2**30, 2)
            except torch.OutOfMemoryError:
                entry["result"] = "out of memory"
            finally:
                del model, optimizer
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            report["results"].append(entry)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--height", type=int, default=INPUT_HEIGHT)
    parser.add_argument("--width", type=int, default=INPUT_WIDTH)
    parser.add_argument("--exams-per-forward", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args(argv)
    print(json.dumps(measure(args.device, args.height, args.width, args.exams_per_forward,
                             args.steps), indent=2))


if __name__ == "__main__":
    main()
