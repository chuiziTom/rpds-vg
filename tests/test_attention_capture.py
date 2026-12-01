"""Instrumentation correctness (task-book requirements 1, 2, 5, 6, 13)."""
import torch
import torch.nn as nn

import pytest

from model.AerialVG.fuse_modules import BiMultiHeadAttention
from model.AerialVG.aerialvg import SharedKernelConv
from rpds.attention.capture import AttentionInstrumentation, _make_forward


def _tiny_attn(v_dim=8, l_dim=8, embed_dim=16, num_heads=2, dropout=0.0):
    torch.manual_seed(0)
    m = BiMultiHeadAttention(v_dim=v_dim, l_dim=l_dim, embed_dim=embed_dim,
                             num_heads=num_heads, dropout=dropout)
    m.eval()
    return m


_DOWN = None


def _down():
    global _DOWN
    if _DOWN is None:
        torch.manual_seed(123)
        _DOWN = SharedKernelConv(kernel_size=3)
        _DOWN.eval()
    return _DOWN


def _run(m, v, l, shapes, sim=0.3):
    down = _down()
    v_in = v.clone()
    l_in = l.clone()
    return m(v_in, l_in, attention_mask_v=None, attention_mask_l=None,
             spatial_shapes=torch.tensor(shapes), sim_parm=torch.tensor(sim),
             up_conv=None, down_conv=down)


def test_head_geometry():
    m = _tiny_attn(embed_dim=1024, num_heads=4)
    assert m.num_heads == 4
    assert m.head_dim == 256
    assert m.num_heads * m.head_dim == m.embed_dim


def test_attention_shapes_and_normalisation():
    m = _tiny_attn()
    shapes = [[4, 4], [2, 2], [1, 1], [1, 1]]
    n_img = sum(h * w for h, w in shapes)
    bsz, n_txt = 1, 5
    v = torch.randn(bsz, n_img, 8)
    l = torch.randn(bsz, n_txt, 8)
    seen = {}

    def cb(probs, probe):
        seen["shape"] = tuple(probs.shape)
        seen["sums"] = probs.sum(-1)
        seen["heads"] = probe.num_heads
        seen["n_vis"] = probe.n_visual
        seen["n_txt"] = probe.n_text
        return None

    with AttentionInstrumentation(nn.Module(), cb) as inst:
        inst.modules = {"enc_fusion_0": m}
        m._rpds_tag = "enc_fusion_0"
        _run(m, v, l, shapes)

    assert seen["shape"] == (bsz * 2, n_txt, n_img)
    assert seen["heads"] == 2
    assert seen["n_vis"] == n_img
    assert seen["n_txt"] == n_txt
    assert torch.allclose(seen["sums"], torch.ones_like(seen["sums"]), atol=1e-5)


def test_capture_only_is_identity():
    """Requirement 13: capture-only must not change the module output."""
    m = _tiny_attn()
    shapes = [[4, 4], [2, 2], [1, 1], [1, 1]]
    n_img = sum(h * w for h, w in shapes)
    v = torch.randn(1, n_img, 8)
    l = torch.randn(1, 5, 8)

    torch.manual_seed(1)
    ref_v, ref_l = _run(m, v, l, shapes)

    def cb(probs, probe):
        return None

    with AttentionInstrumentation(nn.Module(), cb) as inst:
        inst.modules = {"enc_fusion_0": m}
        m._rpds_tag = "enc_fusion_0"
        out_v, out_l = _run(m, v, l, shapes)

    assert torch.equal(ref_v, out_v)
    assert torch.equal(ref_l, out_l)


def test_modification_propagates_to_text_branch_only():
    """Changing attn_probs_l must change delta_l and leave delta_v untouched."""
    m = _tiny_attn()
    shapes = [[4, 4], [2, 2], [1, 1], [1, 1]]
    n_img = sum(h * w for h, w in shapes)
    v = torch.randn(1, n_img, 8)
    l = torch.randn(1, 5, 8)
    torch.manual_seed(2)
    ref_v, ref_l = _run(m, v, l, shapes)

    def cb(probs, probe):
        p = probs.clone()
        p[..., : n_img // 2] = 0.0
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-12)
        return p

    with AttentionInstrumentation(nn.Module(), cb) as inst:
        inst.modules = {"enc_fusion_0": m}
        m._rpds_tag = "enc_fusion_0"
        out_v, out_l = _run(m, v, l, shapes)

    assert torch.equal(ref_v, out_v)          # vision branch untouched
    assert not torch.equal(ref_l, out_l)      # text branch changed


def test_padding_tokens_receive_no_attention():
    m = _tiny_attn()
    shapes = [[4, 4], [2, 2], [1, 1], [1, 1]]
    n_img = sum(h * w for h, w in shapes)
    v = torch.randn(1, n_img, 8)
    l = torch.randn(1, 5, 8)
    mask_v = torch.zeros(1, n_img, dtype=torch.bool)
    mask_v[0, -3:] = True  # last 3 visual tokens are padding

    captured = {}

    def cb(probs, probe):
        captured["probs"] = probs.detach().clone()
        return None

    down = _down()
    with AttentionInstrumentation(nn.Module(), cb) as inst:
        inst.modules = {"enc_fusion_0": m}
        m._rpds_tag = "enc_fusion_0"
        m(v, l, attention_mask_v=mask_v, attention_mask_l=None,
          spatial_shapes=torch.tensor(shapes), sim_parm=torch.tensor(0.3),
          up_conv=None, down_conv=down)

    p = captured["probs"]
    assert torch.isfinite(p).all()
    assert float(p[..., -3:].sum()) == 0.0
    assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)), atol=1e-5)


def test_similarity_update_head_constant_is_inert():
    """The `num_heads = 4` literal in similarity_update must be dead code."""
    import inspect

    from model.AerialVG.fuse_modules import similarity_update

    src = inspect.getsource(similarity_update)
    lines = [l for l in src.splitlines() if "bs_num_heads // num_heads" in l]
    assert lines, "expected the bs = bs_num_heads // num_heads line"
    body_after = src.split(lines[0], 1)[1]
    # `bs` must not be used anywhere after it is assigned
    assert " bs" not in body_after.replace("bs_num_heads", ""), body_after
    assert "bs," not in body_after.replace("bs_num_heads", "")
