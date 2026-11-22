"""Hard masking with explicit protection priority.

Protected instances (target/anchor candidates) always win over suppressed
instances, even when their masks overlap.
"""
from __future__ import annotations

import numpy as np

from rpds.suppression.common import MaskInstance, suppression_stats, union_of


def apply_hard_mask(
    image: np.ndarray,
    instances: list[MaskInstance],
    keep_ids: set[int],
    fill_value: int = 0,
) -> tuple[np.ndarray, dict]:
    """Fill all detected instances except ``keep_ids`` with ``fill_value``.

    Background pixels and undetected regions are left untouched. Pixels covered
    by a kept instance are never modified, even if a suppressed mask overlaps.
    """
    if not instances:
        return image.copy(), {
            "suppressed_pixels": 0,
            "suppression_ratio": 0.0,
            "protected_pixels": 0,
            "kept_instances": 0,
        }
    protect = union_of(instances, keep_ids)
    suppress = union_of(instances, {i.instance_id for i in instances} - keep_ids)
    suppress &= ~protect

    output = image.copy()
    output[suppress] = fill_value
    stats = suppression_stats(suppress, image.shape[0] * image.shape[1])
    stats.update(
        {
            "protected_pixels": int(protect.sum()),
            "kept_instances": len(keep_ids),
            "suppressed_instances": sum(
                1 for i in instances if i.instance_id not in keep_ids
            ),
        }
    )
    return output, stats
