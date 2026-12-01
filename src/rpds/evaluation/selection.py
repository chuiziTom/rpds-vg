"""Prediction-side helpers shared by the R0.1 runners.

GT isolation: ``select_topk`` only looks at model scores.  ``assert_no_gt``
guards the inference manifests.  The actual IoU computation happens in
:mod:`rpds.evaluation.metrics` (the project's existing, paper-validated
implementation) and is only called by the analysis stage.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch

from .metrics import cxcywh_to_xyxy, topk_metrics


def select_topk(scores: torch.Tensor, boxes: torch.Tensor, k: int = 5):
    """Top-k queries by max-class score, sorted descending (official protocol)."""
    k = min(k, scores.shape[0])
    values, indices = scores.topk(k, dim=0)
    order = values.argsort(descending=True)
    return values[order], boxes[indices[order]]


def sample_metrics(top5_boxes, gt_cxcywh) -> Dict:
    res = topk_metrics(np.asarray(top5_boxes, dtype=np.float32),
                       np.asarray(gt_cxcywh, dtype=np.float32), topk=5)
    return {
        "top1_iou": res.top1_iou,
        "best_top5_iou": res.topk_best_iou,
        "top1_hit": int(res.top1_acc),
        "top5_hit": int(res.topk_acc),
    }


_GT_KEYS = {"boxes", "bbox", "gt", "gt_box", "gt_boxes", "target_box", "anchor_box",
            "regions", "labels", "target_id", "anchor_id", "realation"}


def assert_no_gt(sample: dict) -> None:
    bad = _GT_KEYS & set(sample.keys())
    if bad:
        raise AssertionError(f"ground truth leaked into the inference manifest: {sorted(bad)}")
