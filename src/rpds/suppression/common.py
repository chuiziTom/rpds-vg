"""Shared mask utilities for image-level suppression."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class MaskInstance:
    instance_id: int
    mask: np.ndarray  # bool [H, W]
    role: str | None = None

    def __post_init__(self) -> None:
        if self.mask.dtype != np.bool_:
            self.mask = self.mask.astype(bool)
        if self.mask.ndim != 2:
            raise ValueError("mask must be 2-D")


def union_mask(instances: list[MaskInstance]) -> np.ndarray:
    if not instances:
        return np.zeros((0, 0), dtype=bool)
    out = np.zeros_like(instances[0].mask, dtype=bool)
    for instance in instances:
        out |= instance.mask
    return out


def union_of(instances: list[MaskInstance], ids: set[int]) -> np.ndarray:
    if not instances:
        return np.zeros((0, 0), dtype=bool)
    selected = [instance for instance in instances if instance.instance_id in ids]
    return union_mask(selected) if selected else np.zeros_like(instances[0].mask)


def make_neutral(image: np.ndarray, mode: str = "local_blur", blur_kernel: int = 31) -> np.ndarray:
    """Neutral image for soft suppression.

    ``local_blur`` removes high-frequency instance detail while preserving the
    local scene context; ``gray``/``black`` are uniform fills.
    """
    if mode == "gray":
        return np.full_like(image, 127)
    if mode == "black":
        return np.zeros_like(image)
    if mode == "local_blur":
        kernel = max(3, int(blur_kernel) | 1)  # odd
        # PIL radius is roughly kernel/3 for a comparable Gaussian.
        blurred = Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=kernel / 3.0))
        return np.asarray(blurred, dtype=np.uint8)
    raise ValueError(f"unknown neutral mode: {mode}")


def suppression_stats(mask: np.ndarray, image_pixels: int) -> dict:
    suppressed = int(mask.sum())
    return {
        "suppressed_pixels": suppressed,
        "suppression_ratio": float(suppressed / max(image_pixels, 1)),
    }
