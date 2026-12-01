"""Attention diagnostics computed online (never storing full attention maps).

For every HCA layer / head / text role we accumulate

* Target / Anchor / Relation attention mass inside the GT target / anchor box
* Non-annotated-region attention mass
* attention entropy and effective visual token count
* relation consistency  R = sum_pq M_T(p) M_A(q) G(p,q)

This module is only used by ``run_attention_diagnostic.py``: it is a *reader*,
it never returns a modified attention tensor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch

from .token_roles import Role
from .token_roles import TokenRoles
from . import spatial_prior as sp
from .reallocation import effective_token_count, normalise_rows, row_entropy

ROLES_OF_INTEREST = (Role.TARGET, Role.ANCHOR, Role.RELATION)


@dataclass
class AttentionStats:
    rows: List[dict] = field(default_factory=list)

    def add(self, **kw):
        self.rows.append(kw)


class DiagnosticProbe:
    """Callback that records per-(layer, head, role) attention statistics."""

    def __init__(self, cfg: dict, sample_key: str, roles: TokenRoles, gt: dict,
                 layers: Sequence[int] = (0, 1, 2, 3, 4, 5)):
        self.cfg = cfg
        self.sample_key = sample_key
        self.roles = roles
        self.gt = gt
        self.wanted = {f"enc_fusion_{i}" for i in layers}
        self.margin = float(cfg["method"]["relation_margin"])
        self.temperature = float(cfg["method"]["relation_temperature"])
        self.stats = AttentionStats()
        self._masks: Dict[str, torch.Tensor] = {}
        self._coords = None
        self._n_vis = None
        self.calls = 0

    # ---- geometry -------------------------------------------------------- #
    def _prepare(self, probe):
        if self._coords is not None and self._n_vis == probe.n_visual:
            return
        coords, level_ids, sizes = sp.token_coords(
            probe.spatial_shapes, device=probe.spatial_shapes.device, dtype=torch.float32
        )
        self._coords, self._level_ids, self._sizes = coords, level_ids, sizes
        self._n_vis = coords.shape[0]
        zero = torch.zeros(coords.shape[0], dtype=torch.bool, device=coords.device)
        boxes = self.gt.get("all_boxes_xyxy") or []
        self._masks = {
            "target": sp.box_mask(coords, self.gt["target_box_xyxy"]),
            "anchor": (sp.box_mask(coords, self.gt["anchor_box_xyxy"])
                       if self.gt.get("anchor_box_xyxy") else zero),
            "annotated": sp.boxes_mask(coords, boxes) if boxes else zero,
        }
        self._masks["joint"] = self._masks["target"] | self._masks["anchor"]

    # ---- callback -------------------------------------------------------- #
    def __call__(self, probs: torch.Tensor, probe) -> Optional[torch.Tensor]:
        if probe.tag not in self.wanted:
            return None
        self._prepare(probe)
        if self._coords.shape[0] != probe.n_visual:
            raise ValueError(
                f"visual-token mismatch: coords {self._coords.shape[0]} vs attention {probe.n_visual}"
            )
        self.calls += 1
        valid = torch.ones(probs.shape[-1], dtype=torch.bool, device=probs.device)
        if probe.mask_v is not None:
            valid = ~probe.mask_v[0].to(probs.device)

        rel_gt = self.gt.get("relation_target_frame", "none")
        layer_id = int(probe.tag.split("_")[-1])

        with torch.no_grad():
            for h in range(probs.shape[0]):
                p = probs[h]
                per_head: Dict[str, torch.Tensor] = {}
                for role in ROLES_OF_INTEREST:
                    idx = self.roles.indices(role)
                    if not idx:
                        continue
                    m = sp.role_prior(p, idx, valid)
                    if m is not None:
                        per_head[role.value] = m
                for role in ROLES_OF_INTEREST:
                    idx = self.roles.indices(role)
                    if role.value in per_head:
                        self._emit(layer_id, h, role.value, p, idx,
                                   per_head[role.value], valid, rel_gt, per_head)
                self._emit(layer_id, h, "All", p, list(range(p.shape[0])),
                           None, valid, rel_gt, per_head)
        return None

    # ---- row builder ------------------------------------------------------ #
    def _emit(self, layer, head, role_name, p, idx, m, valid, rel_gt, per_head):
        if m is None:
            m = normalise_rows(p[idx].mean(dim=0, keepdim=True), valid)[0]
        ent = float(row_entropy(p[idx], valid).mean())
        eff = float(effective_token_count(p[idx], valid).mean())
        row = dict(
            sample_key=self.sample_key,
            layer=layer,
            head=head,
            role=role_name,
            n_role_tokens=len(idx),
            n_visual=int(valid.sum()),
            mass_target=float(m[self._masks["target"] & valid].sum()),
            mass_anchor=float(m[self._masks["anchor"] & valid].sum()),
            mass_joint=float(m[self._masks["joint"] & valid].sum()),
            mass_annotated=float(m[self._masks["annotated"] & valid].sum()),
            mass_nonannotated=float(m[~self._masks["annotated"] & valid].sum()),
            entropy=ent,
            effective_tokens=eff,
            relation_gt=rel_gt,
            relation_consistency=None,
        )
        if (role_name == Role.TARGET.value
                and Role.ANCHOR.value in per_head
                and rel_gt in sp.SUPPORTED_RELATIONS):
            row["relation_consistency"] = sp.relation_consistency(
                per_head[Role.TARGET.value], per_head[Role.ANCHOR.value],
                self._coords, rel_gt, self.margin, self.temperature,
            )
        self.stats.add(**row)


def summarise(rows: List[dict], by: Sequence[str] = ("role", "layer")) -> List[dict]:
    """Group diagnostic rows and average the numeric columns."""
    from collections import defaultdict

    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[b] for b in by)].append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        rec = {b: k for b, k in zip(by, key)}
        rec["n"] = len(rs)
        for col in ("mass_target", "mass_anchor", "mass_joint", "mass_annotated",
                    "mass_nonannotated", "entropy", "effective_tokens"):
            vals = [float(r[col]) for r in rs if r[col] not in (None, "")]
            rec[col] = sum(vals) / len(vals) if vals else None
        rc = [float(r["relation_consistency"]) for r in rs
              if r.get("relation_consistency") not in (None, "")]
        rec["relation_consistency"] = sum(rc) / len(rc) if rc else None
        out.append(rec)
    return out
