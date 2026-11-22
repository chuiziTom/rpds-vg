"""Spatial relation geometry for AerialVG boxes.

Image coordinates: x grows right, y grows down. Relations are image-plane
relations, not geospatial east/west. Tolerance is scale-adaptive (a fraction of
the larger box), so small objects are not forced into a diagonal relation by a
few pixels.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

Box = Iterable[float]

RELATION_COMPONENTS = {
    "left": {"left", "upper_left", "lower_left"},
    "right": {"right", "upper_right", "lower_right"},
    "above": {"above", "upper_left", "upper_right"},
    "below": {"below", "lower_left", "lower_right"},
    "upper_left": {"upper_left", "left", "above"},
    "upper_right": {"upper_right", "right", "above"},
    "lower_left": {"lower_left", "left", "below"},
    "lower_right": {"lower_right", "right", "below"},
    "center": {"center"},
}


def box_center(box: Box) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def box_size(box: Box) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return max(x2 - x1, 1.0), max(y2 - y1, 1.0)


def normalized_distance(
    box_i: Box, box_j: Box, image_width: float, image_height: float
) -> float:
    """Euclidean center distance divided by the image diagonal."""
    ci = box_center(box_i)
    cj = box_center(box_j)
    diagonal = math.hypot(image_width, image_height)
    if diagonal <= 0:
        return 0.0
    return math.hypot(ci[0] - cj[0], ci[1] - cj[1]) / diagonal


def relative_relations(
    box_i: Box,
    box_j: Box,
    tolerance: float = 0.15,
) -> set[str]:
    """Relations of box_i relative to box_j, allowing multiple candidates.

    Returns a subset of
    ``{left, right, above, below, upper_left, upper_right, lower_left,
    lower_right, center}``. Diagonals also include their component relations so
    downstream role assignment can tolerate annotation granularity.
    """
    cx_i, cy_i = box_center(box_i)
    cx_j, cy_j = box_center(box_j)
    dx = cx_i - cx_j
    dy = cy_i - cy_j
    wi, hi = box_size(box_i)
    wj, hj = box_size(box_j)
    tol_x = max(2.0, tolerance * max(wi, wj))
    tol_y = max(2.0, tolerance * max(hi, hj))

    x_rel = "left" if dx < -tol_x else ("right" if dx > tol_x else None)
    y_rel = "above" if dy < -tol_y else ("below" if dy > tol_y else None)

    if x_rel is None and y_rel is None:
        return {"center"}
    if x_rel is not None and y_rel is not None:
        diagonal = f"{'upper' if y_rel == 'above' else 'lower'}_{x_rel}"
        return {diagonal, x_rel, y_rel}
    return {x_rel} if x_rel is not None else {y_rel}  # type: ignore[return-value]


def relation_matches(actual: set[str], expected: str) -> bool:
    """Whether a geometric relation set satisfies a parsed relation."""
    if expected in actual:
        return True
    return bool(RELATION_COMPONENTS.get(expected, {expected}) & actual)


def relation_score(actual: set[str], expected: str) -> float:
    """A soft 0..1 score for role assignment (exact > component > none)."""
    if expected in actual:
        return 1.0
    if RELATION_COMPONENTS.get(expected, {expected}) & actual:
        return 0.75
    return 0.0


def nearest_instance(boxes: list[Box], ref_box: Box, image_width: float, image_height: float) -> int:
    """Index of the instance whose center is closest to ``ref_box``."""
    if not boxes:
        raise ValueError("boxes must be non-empty")
    distances = [
        normalized_distance(box, ref_box, image_width, image_height) for box in boxes
    ]
    return int(np.argmin(distances))


def pairwise_relation_matrix(
    boxes: list[Box], tolerance: float = 0.15
) -> list[list[set[str]]]:
    """[i][j] = relations of box i relative to box j."""
    return [[relative_relations(box_i, box_j, tolerance) for box_j in boxes] for box_i in boxes]
