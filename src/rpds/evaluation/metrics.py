"""Evaluation metrics, kept separate from inference.

Predictions and ground truth meet only here. Nothing in this module is imported
by the prediction path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def cxcywh_to_xyxy(boxes: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Convert normalized cxcywh boxes to xyxy without changing the backend."""
    if isinstance(boxes, torch.Tensor):
        x, y, w, h = boxes.unbind(-1)
        return torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dim=-1)
    boxes = np.asarray(boxes, dtype=np.float32)
    x, y, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=-1)


def xyxy_to_cxcywh(boxes: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Convert xyxy boxes to cxcywh without changing the backend."""
    if isinstance(boxes, torch.Tensor):
        x1, y1, x2, y2 = boxes.unbind(-1)
        return torch.stack(
            [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=-1
        )
    boxes = np.asarray(boxes, dtype=np.float32)
    x1, y1, x2, y2 = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=-1)


def normalize_xyxy_pixels(
    box_xyxy: np.ndarray, width: float, height: float
) -> np.ndarray:
    """Convert an absolute-pixel xyxy box to normalized cxcywh.

    AerialVG annotations store absolute pixel coordinates; the official
    ``Normalize`` transform converts them to normalized cxcywh before the
    evaluator compares them with model outputs.
    """
    box = np.asarray(box_xyxy, dtype=np.float32).copy()
    if box.max() > 1.5:
        box /= np.asarray([width, height, width, height], dtype=np.float32)
    return xyxy_to_cxcywh(box)


def box_iou(boxes1: np.ndarray | torch.Tensor, boxes2: np.ndarray | torch.Tensor):
    """Pairwise IoU. ``boxes1`` [N,4] and ``boxes2`` [M,4] -> [N,M]."""
    if isinstance(boxes1, torch.Tensor) and isinstance(boxes2, torch.Tensor):
        b1 = boxes1[:, None, :]
        b2 = boxes2[None, :, :]
        inter_x1 = torch.maximum(b1[..., 0], b2[..., 0])
        inter_y1 = torch.maximum(b1[..., 1], b2[..., 1])
        inter_x2 = torch.minimum(b1[..., 2], b2[..., 2])
        inter_y2 = torch.minimum(b1[..., 3], b2[..., 3])
        inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
        area1 = (b1[..., 2] - b1[..., 0]).clamp(min=0) * (b1[..., 3] - b1[..., 1]).clamp(min=0)
        area2 = (b2[..., 2] - b2[..., 0]).clamp(min=0) * (b2[..., 3] - b2[..., 1]).clamp(min=0)
        return inter / (area1 + area2 - inter).clamp(min=1e-6)

    b1 = np.asarray(boxes1, dtype=np.float32)[:, None, :]
    b2 = np.asarray(boxes2, dtype=np.float32)[None, :, :]
    inter_x1 = np.maximum(b1[..., 0], b2[..., 0])
    inter_y1 = np.maximum(b1[..., 1], b2[..., 1])
    inter_x2 = np.minimum(b1[..., 2], b2[..., 2])
    inter_y2 = np.minimum(b1[..., 3], b2[..., 3])
    inter = np.clip(inter_x2 - inter_x1, 0, None) * np.clip(inter_y2 - inter_y1, 0, None)
    area1 = np.clip(b1[..., 2] - b1[..., 0], 0, None) * np.clip(b1[..., 3] - b1[..., 1], 0, None)
    area2 = np.clip(b2[..., 2] - b2[..., 0], 0, None) * np.clip(b2[..., 3] - b2[..., 1], 0, None)
    return inter / np.maximum(area1 + area2 - inter, 1e-6)


@dataclass
class TopKResult:
    top1_iou: float
    top1_acc: bool
    topk_best_iou: float
    topk_acc: bool


def topk_metrics(
    pred_boxes_cxcywh_norm: np.ndarray,
    gt_box_cxcywh_norm: np.ndarray,
    topk: int = 5,
    iou_threshold: float = 0.5,
) -> TopKResult:
    """Official AerialVG protocol.

    Predictions are already sorted by descending score. The official evaluator
    takes the rank-0 box as Top-1 and the best IoU among the first ``topk`` as
    Top-k. Boxes are normalized cxcywh.
    """
    pred = np.asarray(pred_boxes_cxcywh_norm, dtype=np.float32)[:topk]
    gt = np.asarray(gt_box_cxcywh_norm, dtype=np.float32)[None, :]
    ious = box_iou(cxcywh_to_xyxy(pred), cxcywh_to_xyxy(gt))[:, 0]
    top1_iou = float(ious[0]) if len(ious) else 0.0
    return TopKResult(
        top1_iou=top1_iou,
        top1_acc=bool(len(ious) and top1_iou > iou_threshold),
        topk_best_iou=float(ious.max()) if len(ious) else 0.0,
        topk_acc=bool(len(ious) and ious.max() > iou_threshold),
    )
