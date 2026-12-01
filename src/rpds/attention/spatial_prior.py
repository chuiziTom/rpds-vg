"""Visual-token geometry and role/relation attention priors.

Visual tokens of AerialVG are the concatenation of the four FPN levels of the
encoder, in ``spatial_shapes`` order.  For a level with feature map ``H x W``
the token at (row ``j_y``, column ``j_x``) has normalised centre

    x = (j_x + 0.5) / W ,   y = (j_y + 0.5) / H

and levels are concatenated in their original flattened order
(``tests/test_spatial_prior.py`` asserts the exact ordering against a synthetic
grid).

Nothing here uses ground truth.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch

SUPPORTED_RELATIONS = ("left", "right", "above", "below")

#: sign applied to the coordinate so that every relation becomes
#: "sigma((s_q - s_p - margin) / tau)" with p = target token, q = anchor token.
_REL_SIGN = {
    "left": ("x", +1.0),
    "right": ("x", -1.0),
    "above": ("y", +1.0),
    "below": ("y", -1.0),
}


def token_coords(spatial_shapes, device=None, dtype=torch.float32):
    """Return (coords[N,2], level_ids[N], level_sizes) for the visual tokens.

    ``coords[:,0]`` is the normalised x, ``coords[:,1]`` the normalised y.
    """
    if isinstance(spatial_shapes, torch.Tensor):
        shapes = [(int(h), int(w)) for h, w in spatial_shapes.tolist()]
    else:
        shapes = [(int(h), int(w)) for h, w in spatial_shapes]

    dev = device if device is not None else (
        spatial_shapes.device if isinstance(spatial_shapes, torch.Tensor) else "cpu"
    )
    xs, ys, lv, sizes = [], [], [], []
    for l, (H, W) in enumerate(shapes):
        yy = (torch.arange(H, device=dev, dtype=dtype) + 0.5) / H
        xx = (torch.arange(W, device=dev, dtype=dtype) + 0.5) / W
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
        ys.append(grid_y.reshape(-1))
        xs.append(grid_x.reshape(-1))
        lv.append(torch.full((H * W,), l, device=dev, dtype=torch.long))
        sizes.append(H * W)
    coords = torch.stack([torch.cat(xs), torch.cat(ys)], dim=-1)
    return coords, torch.cat(lv), sizes


def box_mask(coords: torch.Tensor, box_xyxy: Sequence[float]) -> torch.Tensor:
    """Boolean mask of tokens whose centre falls inside a normalised xyxy box."""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (
        (coords[:, 0] >= x1) & (coords[:, 0] <= x2)
        & (coords[:, 1] >= y1) & (coords[:, 1] <= y2)
    )


def boxes_mask(coords: torch.Tensor, boxes: Sequence[Sequence[float]]) -> torch.Tensor:
    m = torch.zeros(coords.shape[0], dtype=torch.bool, device=coords.device)
    for b in boxes:
        m |= box_mask(coords, b)
    return m


# --------------------------------------------------------------------------- #
# role priors
# --------------------------------------------------------------------------- #
def role_prior(probs_h: torch.Tensor, token_idx: Sequence[int],
               valid: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """M_r(p) = mean over role tokens of the text->visual attention."""
    idx = [int(i) for i in token_idx if 0 <= int(i) < probs_h.shape[0]]
    if not idx:
        return None
    m = probs_h[torch.as_tensor(idx, device=probs_h.device)].mean(dim=0).float()
    if valid is not None:
        m = m * valid.to(m.dtype)
    s = m.sum()
    if not torch.isfinite(s) or s <= 0:
        return None
    return m / s


def _sigmoid_step(delta: torch.Tensor, tau: float) -> torch.Tensor:
    return torch.sigmoid(delta / tau)


def relation_apply(weights: torch.Tensor, coords: torch.Tensor, relation: str,
                   margin: float, temperature: float, chunk: int = 2048,
                   transpose: bool = False) -> torch.Tensor:
    """Apply the relation compatibility kernel.

    Forward (default)
        ``C[p] = sum_q weights[q] * G(p, q)``   (target positions p)
    Transposed
        ``C[q] = sum_p weights[p] * G(p, q)``   (anchor positions q)

    with ``G(p, q) = sigmoid((s_q - s_p - margin) / temperature)`` and ``s`` the
    coordinate selected by the relation (x for left/right, y for above/below,
    sign-flipped so that every relation uses the same formula).

    Because ``G`` depends only on the 1-D coordinate, tokens that share the
    same coordinate produce exactly the same result.  We therefore group tokens
    by coordinate (at most ``sum_l max(H_l, W_l)`` ~ 300 distinct values for
    AerialVG's four levels), apply a tiny dense kernel in that reduced space and
    scatter back.  This is exact and makes the prior essentially free; the
    ``chunk`` argument is kept for backwards compatibility.
    """
    if relation not in _REL_SIGN:
        raise ValueError(f"unsupported relation for prior: {relation}")
    axis, sign = _REL_SIGN[relation]
    s = (coords[:, 0] if axis == "x" else coords[:, 1]).float() * sign

    w = weights.float()
    uniq, inv = torch.unique(s, return_inverse=True)
    w_bin = torch.zeros(uniq.numel(), dtype=w.dtype, device=w.device)
    w_bin.index_add_(0, inv, w)

    delta = uniq[None, :] - uniq[:, None] - margin          # [U, U]: rows p, cols q
    kernel = _sigmoid_step(delta, temperature)
    if transpose:
        out_bin = kernel.transpose(0, 1) @ w_bin
    else:
        out_bin = kernel @ w_bin
    return out_bin[inv]


def relation_consistency(m_t: torch.Tensor, m_a: torch.Tensor, coords: torch.Tensor,
                         relation: str, margin: float, temperature: float,
                         chunk: int = 2048) -> float:
    """R = sum_p sum_q M_T(p) M_A(q) G(p, q)."""
    c = relation_apply(m_a, coords, relation, margin, temperature, chunk=chunk)
    return float((m_t * c).sum())


def combine_role_relation(m_t: torch.Tensor, m_a: torch.Tensor, coords: torch.Tensor,
                          relation: str, margin: float, temperature: float,
                          gamma: float, eps: float, chunk: int = 2048):
    """Return (P_T, P_A, P_R) as defined in the R0.1 task book section 7.4."""
    c_t = relation_apply(m_a, coords, relation, margin, temperature, chunk=chunk)
    c_a = relation_apply(m_t, coords, relation, margin, temperature, chunk=chunk,
                         transpose=True)

    p_t = m_t * (eps + c_t).pow(gamma)
    p_a = m_a * (eps + c_a).pow(gamma)
    p_t = p_t / p_t.sum().clamp_min(eps)
    p_a = p_a / p_a.sum().clamp_min(eps)
    p_r = p_t + p_a
    p_r = p_r / p_r.sum().clamp_min(eps)
    return p_t, p_a, p_r


def random_permutation(n: int, seed: int, device=None) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) & 0x7FFFFFFF)
    return torch.randperm(n, generator=g).to(device)
