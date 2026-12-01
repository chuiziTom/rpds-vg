"""R0.2 — attention evidence extraction for query re-ranking.

Captures, in a **single forward pass**, the H2 target-token attention of both
HCA layers 4 and 5, as a vector over the multi-scale visual tokens:

    a_p^(l) = mean_{t in TargetTokens} A^(l)[H2, t, p]

NOTHING here uses ground truth.  The vector is stored per sample and the
candidate-box reduction happens offline in :mod:`rpds.reranking.enrichment`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


@dataclass
class LayerEvidence:
    layer: int
    head: int
    vector: np.ndarray                    # [N_visual] float32, sums to 1 over valid tokens
    spatial_shapes: List[List[int]]       # [[H0,W0], ...] as reported by the model
    mask_v: Optional[np.ndarray] = None   # [N_visual] bool, True = padding

    @property
    def n_visual(self) -> int:
        return int(self.vector.shape[0])

    @property
    def n_valid(self) -> int:
        if self.mask_v is None:
            return self.n_visual
        return int((~self.mask_v).sum())

    @property
    def level_sizes(self) -> List[int]:
        return [int(h) * int(w) for h, w in self.spatial_shapes]


@dataclass
class EvidenceBundle:
    layers: Dict[int, LayerEvidence] = field(default_factory=dict)
    n_target_tokens: int = 0
    status: str = "ok"
    skipped_reason: Optional[str] = None

    def get(self, layer: int) -> Optional[LayerEvidence]:
        return self.layers.get(layer)

    @property
    def ok(self) -> bool:
        return self.status == "ok" and bool(self.layers)


class EvidenceCollector:
    """``AttentionInstrumentation`` callback that keeps only two small vectors."""

    def __init__(self, target_token_idx: Sequence[int], layers: Sequence[int] = (4, 5),
                 head: int = 2):
        self.target_idx = [int(i) for i in target_token_idx]
        self.layers = {int(l) for l in layers}
        self.head = int(head)
        self.bundle = EvidenceBundle(n_target_tokens=len(self.target_idx))
        if not self.target_idx:
            self.bundle.status = "no_target_tokens"
            self.bundle.skipped_reason = "no_target_tokens"
        self.calls: Dict[str, int] = {}

    def __call__(self, probs: torch.Tensor, probe) -> Optional[torch.Tensor]:
        tag = probe.tag
        self.calls[tag] = self.calls.get(tag, 0) + 1
        if not tag.startswith("enc_fusion_"):
            return None
        layer = int(tag.split("_")[-1])
        if layer not in self.layers or not self.target_idx:
            return None
        if probe.num_heads <= self.head:
            self.bundle.status = "head_missing"
            return None

        idx = [i for i in self.target_idx if 0 <= i < probs.shape[1]]
        if not idx:
            self.bundle.status = "target_tokens_out_of_range"
            return None
        with torch.no_grad():
            vec = probs[self.head][idx].mean(dim=0).float()
            mask = None
            if probe.mask_v is not None:
                mask = probe.mask_v[0].detach().cpu().numpy().astype(bool)
                vec = vec * (~torch.as_tensor(mask, device=vec.device))
            s = vec.sum()
            if not torch.isfinite(s) or float(s) <= 0:
                self.bundle.status = "degenerate_attention"
                return None
            vec = vec / s
            self.bundle.layers[layer] = LayerEvidence(
                layer=layer,
                head=self.head,
                vector=vec.detach().cpu().numpy().astype(np.float32),
                spatial_shapes=[[int(h), int(w)] for h, w in probe.spatial_shapes.tolist()],
                mask_v=mask,
            )
        return None
