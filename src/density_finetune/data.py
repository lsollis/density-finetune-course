"""Exams as the training stage reads them: prepared images in batches.

An exam whose images cannot be prepared is not dropped silently. It comes back with its reason,
and the caller counts it.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import InputSetting
from .images import VIEWS
from .manifest import Exam
from .preprocess import NotScorable, load_exam_views


class ExamDataset(Dataset):
    """The exams of one set, prepared by an input setting.

    With `max_shift` above 0 the crop of every image is shifted at random, for training. The
    shift of an image depends only on the seed, the epoch, and the exam's place in the list, so
    it is the same however many loading processes are used and whenever a run is resumed.
    """

    def __init__(self, exams: Sequence[Exam], input_setting: InputSetting,
                 max_shift: int = 0, seed: int = 0, epoch: int = 0):
        self.exams = list(exams)
        self.input_setting = input_setting
        self.max_shift = max_shift
        self.seed = seed
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.exams)

    def __getitem__(self, index: int) -> dict:
        exam = self.exams[index]
        rng = (np.random.default_rng([self.seed, self.epoch, index])
               if self.max_shift > 0 else None)
        try:
            views = load_exam_views(exam.image_paths, self.input_setting.preparation,
                                    self.input_setting.image_mode, rng, self.max_shift,
                                    value_bits=self.input_setting.value_bits)
        except NotScorable as problem:
            return {"index": index, "reason": problem.reason}
        return {
            "index": index,
            "label": -1 if exam.density_reference is None else exam.density_reference,
            "views": {view: torch.from_numpy(np.ascontiguousarray(views[view]))[None]
                      for view in VIEWS},
        }


def collate(items: list[dict]):
    """Returns (views, labels, indexes, failed). `views` maps each view to a tensor of shape
    (exams, 1, height, width), or is None if no exam of the batch could be prepared. `failed`
    lists (index, reason) for the exams that could not."""
    good = [item for item in items if "views" in item]
    failed = [(item["index"], item["reason"]) for item in items if "reason" in item]
    if not good:
        return None, None, [], failed
    views = {view: torch.stack([item["views"][view] for item in good]) for view in VIEWS}
    labels = torch.tensor([item["label"] for item in good], dtype=torch.long)
    return views, labels, [item["index"] for item in good], failed


def batches(dataset: ExamDataset, order: Sequence[int], exams_per_batch: int,
            workers: int = 0) -> DataLoader:
    """The exams of `dataset` in the given order, `exams_per_batch` at a time."""
    return DataLoader(dataset, batch_size=exams_per_batch, sampler=list(order),
                      collate_fn=collate, num_workers=workers)
