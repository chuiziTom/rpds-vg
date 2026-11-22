"""Relation-aware soft suppression: I' = W * I + (1 - W) * I_neutral.

Target/anchor protection is applied last, so a distractor mask that overlaps a
protected instance cannot darken those pixels.
"""
from __future__ import annotations

import numpy as np

from rpds.suppression.common import (
    MaskInstance,
    make_neutral,
    suppression_stats,
    union_of,
)


def build_weight_map(
    shape: tuple[int, int],
    instances: list[MaskInstance],
    weights: dict[int, float],
    protect_ids: set[int],
) -> np.ndarray:
    weight_map = np.ones(shape, dtype=np.float32)
    for instance in instances:
        if instance.instance_id in protect_ids:
            continue
        weight = float(weights.get(instance.instance_id, 1.0))
        weight_map[instance.mask] = np.minimum(weight_map[instance.mask], weight)
    if instances and protect_ids:
        protect = union_of(instances, protect_ids)
        weight_map[protect] = 1.0
    return weight_map


def weights_from_roles(
    roles: list,
    target_min: float = 0.20,
    anchor_min: float = 0.15,
    distractor_min: float = 0.50,
    target_weight: float = 1.0,
    anchor_weight: float = 1.0,
    distractor_weight: float = 0.2,
    uncertain_weight: float = 0.7,
    context_weight: float = 0.7,
) -> tuple[dict[int, float], set[int]]:
    """Map role scores to spatial retention weights.

    Target/anchor candidates are protected (weight 1.0 and protected ids).
    Context is kept at a conservative weight but is not protected, so it can
    still overlap a protected target without darkening it.
    """
    weights: dict[int, float] = {}
    protect_ids: set[int] = set()
    for role in roles:
        if role.target_score >= target_min:
            weights[role.instance_id] = target_weight
            protect_ids.add(role.instance_id)
        elif role.anchor_score >= anchor_min:
            weights[role.instance_id] = anchor_weight
            protect_ids.add(role.instance_id)
        elif role.context_score >= 0.50:
            weights[role.instance_id] = context_weight
        elif role.distractor_score >= distractor_min and "distractor" in role.roles:
            weights[role.instance_id] = distractor_weight
        else:
            weights[role.instance_id] = uncertain_weight
    return weights, protect_ids


def apply_soft_mask(
    image: np.ndarray,
    instances: list[MaskInstance],
    weights: dict[int, float],
    protect_ids: set[int],
    neutral_mode: str = "local_blur",
    blur_kernel: int = 31,
) -> tuple[np.ndarray, np.ndarray, dict]:
    neutral = make_neutral(image, mode=neutral_mode, blur_kernel=blur_kernel)
    weight_map = build_weight_map(
        image.shape[:2], instances, weights, protect_ids
    )
    w = weight_map[..., None]
    output = (w * image.astype(np.float32) + (1.0 - w) * neutral.astype(np.float32))
    output = np.clip(output, 0, 255).astype(np.uint8)

    affected = weight_map < 0.999
    stats = suppression_stats(affected, image.shape[0] * image.shape[1])
    stats.update(
        {
            "protected_pixels": int(union_of(instances, protect_ids).sum())
            if instances and protect_ids
            else 0,
            "neutral_mode": neutral_mode,
            "mean_weight_in_affected": float(weight_map[affected].mean())
            if affected.any()
            else 1.0,
        }
    )
    return output, weight_map, stats
