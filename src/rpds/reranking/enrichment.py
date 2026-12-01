"""Candidate-box attention evidence and area correction.

For a candidate box ``b`` and a per-sample attention vector ``a_p`` over the
multi-scale visual tokens:

    M_b = sum_{p in b} a_p                    attention mass inside the box
    N_b = #{p in b, valid}                    number of valid tokens inside
    N   = #{p valid}                          number of valid tokens in total

    S(b) = log( (M_b + eps) / (N_b / N + eps) )        eps = 1e-6

``S`` is an *enrichment*: 0 means "the box receives exactly the attention it
would receive under a uniform distribution over the visual field", so uniform
attention cannot favour large boxes.  Token counts — not geometric area — are
used because AerialVG's visual field is the concatenation of four FPN levels
whose token density is far from uniform in image space.

GT-free: everything here is computed from model outputs and attention only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from ..attention import spatial_prior as sp


# --------------------------------------------------------------------------- #
# box conversions
# --------------------------------------------------------------------------- #
def cxcywh_to_xyxy_np(boxes) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64)
    cx, cy, w, h = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=-1)


def xyxy_to_cxcywh_np(boxes) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64)
    x1, y1, x2, y2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1], axis=-1)


def sanitize_boxes(boxes_cxcywh, eps: float = 1e-9) -> np.ndarray:
    """Make boxes finite and non-degenerate (width/height > 0)."""
    b = np.asarray(boxes_cxcywh, dtype=np.float64).copy()
    b[~np.isfinite(b)] = 0.0
    b[..., 2] = np.maximum(b[..., 2], eps)
    b[..., 3] = np.maximum(b[..., 3], eps)
    return b


# --------------------------------------------------------------------------- #
# per-box statistics
# --------------------------------------------------------------------------- #
def box_mask_np(coords: np.ndarray, box_xyxy: Sequence[float]) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return ((coords[:, 0] >= x1) & (coords[:, 0] <= x2)
            & (coords[:, 1] >= y1) & (coords[:, 1] <= y2))


def coords_for(spatial_shapes, device="cpu") -> np.ndarray:
    coords, _, _ = sp.token_coords(spatial_shapes, device=device, dtype=torch.float32)
    return coords.cpu().numpy()


@dataclass
class BoxEvidence:
    mass: np.ndarray        # [K]
    n_tokens: np.ndarray    # [K] int
    enrichment: np.ndarray  # [K]
    valid: np.ndarray       # [K] bool
    n_total_tokens: int


def compute_box_evidence(attention: np.ndarray, spatial_shapes, boxes_cxcywh,
                         mask_v: Optional[np.ndarray] = None, eps: float = 1e-6,
                         coords: Optional[np.ndarray] = None) -> BoxEvidence:
    """M_b, N_b and the area-corrected enrichment for a list of candidate boxes."""
    a = np.asarray(attention, dtype=np.float64).reshape(-1)
    if coords is None:
        coords = coords_for(spatial_shapes)
    if coords.shape[0] != a.shape[0]:
        raise ValueError(f"attention/coords length mismatch: {a.shape[0]} vs {coords.shape[0]}")

    valid = np.ones(a.shape[0], dtype=bool) if mask_v is None else (~np.asarray(mask_v, bool))
    a = np.where(valid, a, 0.0)
    n_total = int(valid.sum())
    if n_total == 0:
        raise ValueError("no valid visual tokens")

    boxes = sanitize_boxes(boxes_cxcywh)
    xyxy = cxcywh_to_xyxy_np(boxes)
    k = xyxy.shape[0]
    mass = np.zeros(k, dtype=np.float64)
    n_tok = np.zeros(k, dtype=np.int64)
    for i in range(k):
        m = box_mask_np(coords, xyxy[i]) & valid
        n_tok[i] = int(m.sum())
        mass[i] = float(a[m].sum())

    expected = n_tok.astype(np.float64) / float(n_total)
    ok = n_tok > 0
    enrich = np.zeros(k, dtype=np.float64)
    enrich[ok] = np.log((mass[ok] + eps) / (expected[ok] + eps))
    enrich[~ok] = -np.inf          # explicit "invalid candidate" score
    return BoxEvidence(mass=mass, n_tokens=n_tok, enrichment=enrich,
                       valid=ok, n_total_tokens=n_total)


# --------------------------------------------------------------------------- #
# ranking primitives
# --------------------------------------------------------------------------- #
def ranks_of(values: np.ndarray, descending: bool = True) -> np.ndarray:
    """Dense ranks 0..K-1; ties are broken by the original index (stable)."""
    v = np.asarray(values, dtype=np.float64)
    v = np.where(np.isfinite(v), v, -np.inf if descending else np.inf)
    order = np.argsort(-v if descending else v, kind="stable")
    ranks = np.empty(len(v), dtype=np.int64)
    ranks[order] = np.arange(len(v))
    return ranks


def rank_quality(ranks: np.ndarray, k: int = 5) -> np.ndarray:
    """Q = 1 - r/(K-1), so the best rank maps to 1 and the worst to 0."""
    if k <= 1:
        return np.ones(len(ranks))
    return 1.0 - ranks.astype(np.float64) / float(k - 1)


def fuse_rank_order(original_ranks: np.ndarray, attention_ranks: np.ndarray,
                    lam: float, k: int = 5) -> np.ndarray:
    """Return the new ordering (indices) under Q = Q_o + lam * Q_a."""
    q = rank_quality(original_ranks, k) + float(lam) * rank_quality(attention_ranks, k)
    # stable sort keeps the original order on ties
    return np.argsort(-q, kind="stable")
