"""R2AR: Role-aware Relation-preserving Attention Reallocation (inference-time).

Everything here is GT-free: the priors are built from the model's *own* current
attention and from the parsed instruction; no box ever enters this file.

Conditions (task book section 8)
--------------------------------
A  Original attention            (no modification)
B  Global attention sharpening   A' = Norm(A ** 1.25)
C  Visual sink suppression       top-1% per-head sink tokens damped by 0.5
D  Role-only reallocation        Target / Anchor role priors only
E  Role + relation (R2AR)        full method
F  Random relation prior         E with the relation prior spatially permuted
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch

from ..common import stable_hash
from .token_roles import Role, TokenRoles
from . import spatial_prior as sp

CONDITIONS = ("A", "B", "C", "D", "E", "F")

CONDITION_NAMES = {
    "A": "Original",
    "B": "GlobalSharpen",
    "C": "SinkSuppress",
    "D": "RoleOnly",
    "E": "RoleRelation",
    "F": "RandomRelation",
}


@dataclass
class ReallocConfig:
    gamma: float = 1.0
    epsilon: float = 1e-6
    sharpen_power: float = 1.25
    sink_quantile: float = 0.99
    sink_damping: float = 0.5
    protect_quantile: float = 0.95
    relation_margin: float = 0.02
    relation_temperature: float = 0.05
    random_seed: int = 20261201
    chunk: int = 2048

    @classmethod
    def from_cfg(cls, cfg: dict) -> "ReallocConfig":
        m = cfg["method"]
        return cls(
            gamma=float(m["gamma"]),
            epsilon=float(m["epsilon"]),
            sharpen_power=float(m["global_sharpen_power"]),
            sink_quantile=float(m["sink_quantile"]),
            sink_damping=float(m["sink_damping"]),
            protect_quantile=float(m.get("protect_quantile", 0.95)),
            relation_margin=float(m["relation_margin"]),
            relation_temperature=float(m["relation_temperature"]),
            random_seed=int(m["random_seed"]),
            chunk=int(m.get("prior_chunk", 2048)),
        )


# --------------------------------------------------------------------------- #
# primitives (all operate on [T, N] rows that sum to 1 over valid tokens)
# --------------------------------------------------------------------------- #
def normalise_rows(p: torch.Tensor, valid: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p = p * valid.to(p.dtype)
    s = p.sum(dim=-1, keepdim=True)
    return p / s.clamp_min(eps)


def apply_prior(p: torch.Tensor, prior: torch.Tensor, gamma: float, eps: float,
                valid: torch.Tensor) -> torch.Tensor:
    """A' = Norm[ A * (eps + prior) ** gamma ]."""
    factor = (eps + prior.clamp_min(0.0)).pow(gamma)
    return normalise_rows(p * factor[None, :], valid)


def suppress_sinks(p: torch.Tensor, sink_mask: torch.Tensor, protect_mask: torch.Tensor,
                   damping: float, valid: torch.Tensor) -> torch.Tensor:
    scale = torch.ones_like(p[0])
    scale[sink_mask & ~protect_mask] = damping
    return normalise_rows(p * scale[None, :], valid)


def top_quantile_mask(scores: torch.Tensor, valid: torch.Tensor, q: float) -> torch.Tensor:
    v = scores[valid]
    if v.numel() == 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    thr = torch.quantile(v.float(), q)
    return (scores >= thr) & valid


# --------------------------------------------------------------------------- #
# reallocator
# --------------------------------------------------------------------------- #
class Reallocator:
    """Builds the per-head attention prior for one sample and applies it."""

    def __init__(self, condition: str, cfg: ReallocConfig, roles: TokenRoles,
                 relation: Optional[str], sample_key: str):
        if condition not in CONDITIONS:
            raise ValueError(f"unknown condition {condition}")
        self.condition = condition
        self.cfg = cfg
        self.roles = roles
        self.relation = relation
        self.sample_key = sample_key
        self.cache: Dict[str, object] = {}
        self.skipped_reason: Optional[str] = None

    # ---- role index sets ------------------------------------------------ #
    def _idx(self, role: Role):
        return self.roles.indices(role)

    @property
    def usable_role_only(self) -> bool:
        return len(self._idx(Role.TARGET)) > 0 and len(self._idx(Role.ANCHOR)) > 0

    @property
    def usable_relation(self) -> bool:
        return self.usable_role_only and self.relation in sp.SUPPORTED_RELATIONS

    # ---- main entry ------------------------------------------------------ #
    def __call__(self, probs: torch.Tensor, probe) -> Optional[torch.Tensor]:
        cfg = self.cfg
        if probs.shape[0] != probe.num_heads:
            # batch > 1 is deliberately unsupported for R0.1
            raise ValueError(
                f"expected batch=1 attention of shape [H,T,N]; got {tuple(probs.shape)}"
            )
        H, T, N = probs.shape
        valid = torch.ones(N, dtype=torch.bool, device=probs.device)
        if probe.mask_v is not None:
            valid = ~probe.mask_v[0].to(probs.device)

        if self.condition == "A":
            return None
        if self.condition == "B":
            p = probs.clamp_min(0.0).pow(cfg.sharpen_power)
            return normalise_rows(p, valid, cfg.epsilon)

        coords, _, sizes = sp.token_coords(
            probe.spatial_shapes, device=probs.device, dtype=torch.float32
        )
        if coords.shape[0] != N:
            raise ValueError(f"coordinate/token mismatch {coords.shape[0]} vs {N}")

        if self.condition == "C":
            return self._sink(probs, valid, coords)
        if self.condition == "D":
            return self._role_only(probs, valid, coords)
        if self.condition in ("E", "F"):
            return self._role_relation(probs, valid, coords)
        raise ValueError(self.condition)

    # ---- condition C ----------------------------------------------------- #
    def _sink(self, probs, valid, coords):
        cfg = self.cfg
        out = probs.clone()
        t_idx = self._idx(Role.TARGET)
        a_idx = self._idx(Role.ANCHOR)
        for h in range(probs.shape[0]):
            p = probs[h]
            s = p.mean(dim=0)
            sink = top_quantile_mask(s, valid, cfg.sink_quantile)
            protect = torch.zeros_like(sink)
            for idx in (t_idx, a_idx):
                prior = sp.role_prior(p, idx, valid)
                if prior is not None:
                    protect |= top_quantile_mask(prior, valid, cfg.protect_quantile)
            out[h] = suppress_sinks(p, sink, protect, cfg.sink_damping, valid)
        return out

    # ---- condition D ----------------------------------------------------- #
    def _role_only(self, probs, valid, coords):
        cfg = self.cfg
        if not self.usable_role_only:
            self.skipped_reason = "no_role_tokens"
            return None
        t_idx, a_idx = self._idx(Role.TARGET), self._idx(Role.ANCHOR)
        out = probs.clone()
        for h in range(probs.shape[0]):
            p = probs[h]
            m_t = sp.role_prior(p, t_idx, valid)
            m_a = sp.role_prior(p, a_idx, valid)
            rows = p.clone()
            if m_t is not None:
                rows[t_idx] = apply_prior(p[t_idx], m_t, cfg.gamma, cfg.epsilon, valid)
            if m_a is not None:
                rows[a_idx] = apply_prior(p[a_idx], m_a, cfg.gamma, cfg.epsilon, valid)
            out[h] = rows
        return out

    # ---- conditions E / F ------------------------------------------------ #
    def _role_relation(self, probs, valid, coords):
        cfg = self.cfg
        if not self.usable_relation:
            self.skipped_reason = "relation_not_applicable"
            return None
        t_idx, a_idx = self._idx(Role.TARGET), self._idx(Role.ANCHOR)
        r_idx = self._idx(Role.RELATION)
        out = probs.clone()
        rel = self.relation
        for h in range(probs.shape[0]):
            p = probs[h]
            m_t = sp.role_prior(p, t_idx, valid)
            m_a = sp.role_prior(p, a_idx, valid)
            if m_t is None or m_a is None:
                continue
            if self.condition == "F":
                perm = sp.random_permutation(
                    probs.shape[-1],
                    stable_hash(self.sample_key, h, cfg.random_seed % 100000),
                    device=probs.device,
                )
                m_t_r, m_a_r = m_t[perm], m_a[perm]
            else:
                m_t_r, m_a_r = m_t, m_a
            p_t, p_a, p_r = sp.combine_role_relation(
                m_t_r, m_a_r, coords, rel,
                margin=cfg.relation_margin,
                temperature=cfg.relation_temperature,
                gamma=cfg.gamma, eps=cfg.epsilon, chunk=cfg.chunk,
            )
            rows = p.clone()
            rows[t_idx] = apply_prior(p[t_idx], p_t, cfg.gamma, cfg.epsilon, valid)
            rows[a_idx] = apply_prior(p[a_idx], p_a, cfg.gamma, cfg.epsilon, valid)
            if r_idx:
                rows[r_idx] = apply_prior(p[r_idx], p_r, cfg.gamma, cfg.epsilon, valid)
            out[h] = rows
        return out


def make_reallocator(condition: str, cfg: dict, roles: TokenRoles,
                     relation: Optional[str], sample_key: str) -> Reallocator:
    return Reallocator(condition, ReallocConfig.from_cfg(cfg), roles, relation, sample_key)


# --------------------------------------------------------------------------- #
# attention bookkeeping
# --------------------------------------------------------------------------- #
def kl_rows(p: torch.Tensor, q: torch.Tensor, valid: torch.Tensor,
            eps: float = 1e-12) -> torch.Tensor:
    """KL(p || q) for every row, restricted to valid visual tokens."""
    p = p * valid
    q = q * valid
    p = p / p.sum(-1, keepdim=True).clamp_min(eps)
    q = q / q.sum(-1, keepdim=True).clamp_min(eps)
    return (p * (p.clamp_min(eps).log() - q.clamp_min(eps).log())).sum(-1)


def row_entropy(p: torch.Tensor, valid: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p = p * valid
    p = p / p.sum(-1, keepdim=True).clamp_min(eps)
    return -(p * p.clamp_min(eps).log()).sum(-1)


def effective_token_count(p: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return row_entropy(p, valid).exp()
