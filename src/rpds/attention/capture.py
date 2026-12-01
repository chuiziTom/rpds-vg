"""Attention instrumentation for AerialVG's cross-modal HCA blocks.

Design
------
The upstream AerialVG checkout in ``third_party/AerialVG`` is **not modified**.
We temporarily rebind :meth:`BiMultiHeadAttention.forward` to a byte-for-byte
copy of the upstream implementation that additionally calls a user callback at
one single point: immediately after

    attn_weights_l = attn_weights_l.softmax(dim=-1)

and before the dropout that produces ``attn_probs_l``.  This is exactly the
intervention point required by the R0.1 task book (section 5.2).

``attn_probs_l`` has logical shape ``[B*H, N_text, N_visual]``: it is the
distribution *text token -> visual tokens*.  ``attn_probs_v`` (visual -> text)
is never touched.

The reimplementation is guarded by
``tests/test_attention_capture.py::test_capture_only_is_identity``: with the
callback returning ``None`` the model output must be bit-identical to the
uninstrumented model.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch
import torch.nn.functional as F

from ..common import add_aerialvg_to_path


# --------------------------------------------------------------------------- #
# module tagging
# --------------------------------------------------------------------------- #
def hca_modules(model) -> Dict[str, torch.nn.Module]:
    """Return {"enc_fusion_<i>": BiMultiHeadAttention, ...} actually in the model."""
    out: Dict[str, torch.nn.Module] = {}
    tr = getattr(model, "transformer", None)
    enc = getattr(tr, "encoder", None) if tr is not None else None
    layers = getattr(enc, "fusion_layers", None) if enc is not None else None
    if not layers:
        return out
    for i, blk in enumerate(layers):
        attn = getattr(blk, "attn", None)
        if attn is not None:
            out[f"enc_fusion_{i}"] = attn
    return out


# --------------------------------------------------------------------------- #
# the callback contract
# --------------------------------------------------------------------------- #
@dataclass
class AttentionProbe:
    """Everything a callback may look at for one HCA invocation."""

    tag: str
    bsz: int
    num_heads: int
    n_text: int
    n_visual: int
    spatial_shapes: Optional[torch.Tensor]
    mask_v: Optional[torch.Tensor]      # [bsz, n_visual] bool, True = padded
    module: object = None

    @property
    def device(self):
        return self.spatial_shapes.device if self.spatial_shapes is not None else "cpu"

    @property
    def level_sizes(self) -> List[int]:
        if self.spatial_shapes is None:
            return []
        return [int(h) * int(w) for h, w in self.spatial_shapes]


#: callback(probs, probe) -> Tensor | None
AttentionCallback = Callable[[torch.Tensor, AttentionProbe], Optional[torch.Tensor]]


_STATE: Dict[str, object] = {
    "active": False,
    "callback": None,
    "calls": None,
    "orig_forward": None,
}


# --------------------------------------------------------------------------- #
# the instrumented forward (verbatim copy of upstream + one hook)
# --------------------------------------------------------------------------- #
def _make_forward():
    from model.AerialVG.fuse_modules import similarity_update

    def forward(self, v, l, attention_mask_v=None, attention_mask_l=None,
                spatial_shapes=None, sim_parm=None, up_conv=None, down_conv=None):
        bsz, tgt_len, _ = v.size()

        query_states = self.v_proj(v) * self.scale
        key_states = self._shape(self.l_proj(l), -1, bsz)
        value_v_states = self._shape(self.values_v_proj(v), -1, bsz)
        value_l_states = self._shape(self.values_l_proj(l), -1, bsz)

        proj_shape = (bsz * self.num_heads, -1, self.head_dim)
        query_states = self._shape(query_states, tgt_len, bsz).view(*proj_shape)
        key_states = key_states.view(*proj_shape)
        value_v_states = value_v_states.view(*proj_shape)
        value_l_states = value_l_states.view(*proj_shape)

        src_len = key_states.size(1)
        attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))  # bs*nhead, nimg, ntxt
        attn_weights = similarity_update(
            attn_weights, spatial_shapes, alpha=sim_parm, beta=sim_parm,
            up_conv=up_conv, down_conv=down_conv,
        )
        if attn_weights.size() != (bsz * self.num_heads, tgt_len, src_len):
            raise ValueError(
                f"Attention weights should be of size "
                f"{(bsz * self.num_heads, tgt_len, src_len)}, but is {attn_weights.size()}"
            )

        if self.stable_softmax_2d:
            attn_weights = attn_weights - attn_weights.max()

        if self.clamp_min_for_underflow:
            attn_weights = torch.clamp(attn_weights, min=-50000)
        if self.clamp_max_for_overflow:
            attn_weights = torch.clamp(attn_weights, max=50000)

        attn_weights_T = attn_weights.transpose(1, 2)
        attn_weights_l = attn_weights_T - torch.max(attn_weights_T, dim=-1, keepdim=True)[0]
        if self.clamp_min_for_underflow:
            attn_weights_l = torch.clamp(attn_weights_l, min=-50000)
        if self.clamp_max_for_overflow:
            attn_weights_l = torch.clamp(attn_weights_l, max=50000)

        # mask vision for language
        mask_v_raw = attention_mask_v
        if attention_mask_v is not None:
            attention_mask_v = (
                attention_mask_v[:, None, None, :].repeat(1, self.num_heads, 1, 1).flatten(0, 1)
            )
            attn_weights_l.masked_fill_(attention_mask_v, float("-inf"))

        attn_weights_l = attn_weights_l.softmax(dim=-1)

        # ============================ R0.1 HOOK ============================ #
        if _STATE["active"]:
            cb = _STATE["callback"]
            if cb is not None:
                probe = AttentionProbe(
                    tag=getattr(self, "_rpds_tag", "unknown"),
                    bsz=bsz,
                    num_heads=self.num_heads,
                    n_text=src_len,
                    n_visual=tgt_len,
                    spatial_shapes=spatial_shapes,
                    mask_v=mask_v_raw,
                    module=self,
                )
                calls = _STATE["calls"]
                if calls is not None:
                    calls[probe.tag] = calls.get(probe.tag, 0) + 1
                out = cb(attn_weights_l, probe)
                if out is not None:
                    if out.shape != attn_weights_l.shape:
                        raise ValueError(
                            f"callback changed shape {tuple(attn_weights_l.shape)} -> {tuple(out.shape)}"
                        )
                    if out.dtype != attn_weights_l.dtype:
                        out = out.to(attn_weights_l.dtype)
                    attn_weights_l = out
        # =================================================================== #

        # mask language for vision
        if attention_mask_l is not None:
            attention_mask_l = (
                attention_mask_l[:, None, None, :].repeat(1, self.num_heads, 1, 1).flatten(0, 1)
            )
            attn_weights.masked_fill_(attention_mask_l, float("-inf"))
        attn_weights_v = attn_weights.softmax(dim=-1)

        attn_probs_v = F.dropout(attn_weights_v, p=self.dropout, training=self.training)
        attn_probs_l = F.dropout(attn_weights_l, p=self.dropout, training=self.training)

        attn_output_v = torch.bmm(attn_probs_v, value_l_states)
        attn_output_l = torch.bmm(attn_probs_l, value_v_states)

        if attn_output_v.size() != (bsz * self.num_heads, tgt_len, self.head_dim):
            raise ValueError(
                f"`attn_output_v` should be of size "
                f"{(bsz, self.num_heads, tgt_len, self.head_dim)}, but is {attn_output_v.size()}"
            )
        if attn_output_l.size() != (bsz * self.num_heads, src_len, self.head_dim):
            raise ValueError(
                f"`attn_output_l` should be of size "
                f"{(bsz, self.num_heads, src_len, self.head_dim)}, but is {attn_output_l.size()}"
            )

        attn_output_v = attn_output_v.view(bsz, self.num_heads, tgt_len, self.head_dim)
        attn_output_v = attn_output_v.transpose(1, 2)
        attn_output_v = attn_output_v.reshape(bsz, tgt_len, self.embed_dim)

        attn_output_l = attn_output_l.view(bsz, self.num_heads, src_len, self.head_dim)
        attn_output_l = attn_output_l.transpose(1, 2)
        attn_output_l = attn_output_l.reshape(bsz, src_len, self.embed_dim)

        attn_output_v = self.out_v_proj(attn_output_v)
        attn_output_l = self.out_l_proj(attn_output_l)

        return attn_output_v, attn_output_l

    return forward


# --------------------------------------------------------------------------- #
# installer
# --------------------------------------------------------------------------- #
class AttentionInstrumentation:
    """Context manager that installs the instrumented forward pass.

    Parameters
    ----------
    model
        The AerialVG model instance (used to tag the HCA modules).
    callback
        ``callback(probs, probe)``.  Return ``None`` to leave the attention
        untouched (capture only), or a tensor of the same shape to replace it.
    """

    def __init__(self, model, callback: Optional[AttentionCallback] = None):
        self.model = model
        self.callback = callback
        self.calls: Dict[str, int] = {}
        self.modules = hca_modules(model)

    def __enter__(self):
        add_aerialvg_to_path_cached()
        from model.AerialVG.fuse_modules import BiMultiHeadAttention

        if _STATE["orig_forward"] is None:
            _STATE["orig_forward"] = BiMultiHeadAttention.forward
        BiMultiHeadAttention.forward = _make_forward()
        for tag, mod in self.modules.items():
            mod._rpds_tag = tag
        _STATE.update(active=True, callback=self.callback, calls=self.calls)
        return self

    def __exit__(self, *exc):
        from model.AerialVG.fuse_modules import BiMultiHeadAttention

        _STATE.update(active=False, callback=None, calls=None)
        if _STATE["orig_forward"] is not None:
            BiMultiHeadAttention.forward = _STATE["orig_forward"]
        for mod in self.modules.values():
            if hasattr(mod, "_rpds_tag"):
                delattr(mod, "_rpds_tag")
        return False

    # ---- convenience ---------------------------------------------------- #
    def capture_only(self):
        return AttentionInstrumentation(self.model, None)


_ADDS: List[str] = []


def add_aerialvg_to_path_cached():
    if _ADDS:
        return _ADDS[0]
    from ..common import PROJECT_ROOT

    p = str(PROJECT_ROOT / "third_party" / "AerialVG")
    _ADDS.append(p)
    return p
