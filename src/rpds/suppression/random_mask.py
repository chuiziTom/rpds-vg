"""Area-matched random occlusion control.

The random regions are sampled uniformly over the image. Ground truth is never
consulted, and the sampler does not deliberately avoid the target. The only
constraint is that the union area matches the RPDS suppressed area.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np


@dataclass
class RandomMaskResult:
    mask: np.ndarray
    rects: list[tuple[int, int, int, int]]
    seed: int
    area_pixels: int
    area_ratio: float


def area_matched_random_mask(
    height: int,
    width: int,
    target_area_pixels: int,
    seed: int,
    num_rects: int = 4,
    tolerance: float = 0.05,
    max_attempts: int = 100,
) -> RandomMaskResult:
    if target_area_pixels <= 0:
        return RandomMaskResult(
            mask=np.zeros((height, width), dtype=bool),
            rects=[],
            seed=seed,
            area_pixels=0,
            area_ratio=0.0,
        )
    target_area_pixels = min(target_area_pixels, height * width)
    rng = random.Random(seed)
    per_rect = target_area_pixels / max(num_rects, 1)
    best = None
    for _ in range(max_attempts):
        rects = []
        mask = np.zeros((height, width), dtype=bool)
        for _ in range(max(num_rects, 1)):
            aspect = rng.uniform(0.5, 2.0)
            h = int(round(math.sqrt(per_rect / aspect)))
            w = int(round(per_rect / max(h, 1)))
            h = max(1, min(h, height))
            w = max(1, min(w, width))
            x = rng.randint(0, max(width - w, 0))
            y = rng.randint(0, max(height - h, 0))
            rects.append((x, y, x + w, y + h))
            mask[y : y + h, x : x + w] = True
        area = int(mask.sum())
        if best is None or abs(area - target_area_pixels) < abs(best[0] - target_area_pixels):
            best = (area, mask, rects)
        if abs(area - target_area_pixels) <= tolerance * target_area_pixels:
            break
    assert best is not None
    area, mask, rects = best
    return RandomMaskResult(
        mask=mask,
        rects=rects,
        seed=seed,
        area_pixels=area,
        area_ratio=float(area / (height * width)),
    )
