"""Re-ranking methods, controls and the random-attention null distribution.

The candidate set is fixed: the model's own Top-5 queries by score.  Re-ranking
only permutes those five boxes, so Top-5 Hit and Best-of-5 IoU are invariant by
construction (asserted in the analysis and in a unit test).

Controls
--------
* ``original``      – the model's own order
* ``attention_only``– order by attention enrichment S(b)
* ``fusion``        – Q = Q_o + lam * Q_a
* ``random_attn``   – the *same* five enrichment values, randomly re-assigned to
                      the five candidates (100 deterministic permutations),
                      then the *same* fusion with the *same* lambda
* ``area_only``     – order by number of visual tokens inside the box
* ``raw_mass``      – order by raw attention mass M_b (area-correction ablation)

The R0.1 defect is deliberately avoided: R0.2 does **not** permute the
attention/relation maps; it permutes only the box <-> score correspondence, which
is the correct null for "is this particular assignment better than chance".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..common import stable_hash
from .enrichment import fuse_rank_order, ranks_of

K = 5


@dataclass(frozen=True)
class Method:
    """A single re-ranking rule."""

    kind: str                 # original | attention_only | fusion | area_only | raw_mass
    layer: Optional[int] = None
    head: int = 2
    lam: float = 0.0
    perm_seed: Optional[int] = None     # not None -> random-attention control

    @property
    def name(self) -> str:
        if self.kind == "original":
            return "original"
        if self.kind == "attention_only":
            return f"attention_only_L{self.layer}"
        if self.kind == "area_only":
            return "area_only"
        if self.kind == "raw_mass":
            return f"raw_mass_L{self.layer}"
        if self.perm_seed is not None:
            return f"random_attn_L{self.layer}_lam{self.lam}_p{self.perm_seed}"
        return f"fusion_L{self.layer}_lam{self.lam}"

    @property
    def is_control(self) -> bool:
        return self.kind in ("area_only", "raw_mass") or self.perm_seed is not None


def _order_from_scores(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")


def apply_method(method: Method, box_evidence: Dict[int, "object"],
                 sample_key: str, base_seed: int = 20261202) -> np.ndarray:
    """Return the re-ordered indices of the (unchanged) Top-5 candidate list.

    ``box_evidence`` maps layer -> BoxEvidence for this sample.
    """
    k = K
    if method.kind == "original":
        return np.arange(k)

    if method.kind == "area_only":
        ev = box_evidence[method.layer] if method.layer in box_evidence else next(
            iter(box_evidence.values()))
        return _order_from_scores(np.where(ev.valid, ev.n_tokens.astype(float), -np.inf))

    if method.kind == "raw_mass":
        ev = box_evidence[method.layer]
        return _order_from_scores(np.where(ev.valid, ev.mass, -np.inf))

    ev = box_evidence[method.layer]
    enrich = np.where(ev.valid, ev.enrichment, -np.inf)

    if method.kind == "attention_only":
        return _order_from_scores(enrich)

    if method.kind == "fusion":
        values = enrich
        if method.perm_seed is not None:
            seed = stable_hash(sample_key, method.perm_seed, base_seed)
            rng = np.random.default_rng(seed)
            values = enrich.copy()
            values[:] = enrich[rng.permutation(k)]
        orig_ranks = np.arange(k)
        att_ranks = ranks_of(values, descending=True)
        return fuse_rank_order(orig_ranks, att_ranks, method.lam, k)

    raise ValueError(f"unknown method kind {method.kind}")


def method_grid(layers: Sequence[int], lambdas: Sequence[float], head: int = 2) -> List[Method]:
    out = [Method("original"), Method("area_only")]
    for l in layers:
        out.append(Method("attention_only", layer=l, head=head))
        out.append(Method("raw_mass", layer=l, head=head))
        for lam in lambdas:
            out.append(Method("fusion", layer=l, head=head, lam=lam))
    return out


def random_null_methods(layer: int, lam: float, n_perm: int, head: int = 2) -> List[Method]:
    return [Method("fusion", layer=layer, head=head, lam=lam, perm_seed=i)
            for i in range(n_perm)]


def top1_from_order(order: np.ndarray) -> int:
    """Which original candidate index ends up first."""
    return int(order[0])
