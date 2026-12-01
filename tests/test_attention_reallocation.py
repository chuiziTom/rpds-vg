"""R2AR operators and the A-F conditions (requirements 4, 5, 6, 10, 11, 12)."""
import torch

import pytest

from rpds.attention import spatial_prior as sp
from rpds.attention.reallocation import (ReallocConfig, Reallocator, apply_prior,
                                         normalise_rows, row_entropy, top_quantile_mask)
from rpds.attention.token_roles import Role, TokenRoles


class _Probe:
    def __init__(self, n_visual, n_text, num_heads, shapes, mask_v=None):
        self.tag = "enc_fusion_5"
        self.bsz = 1
        self.num_heads = num_heads
        self.n_text = n_text
        self.n_visual = n_visual
        self.spatial_shapes = torch.tensor(shapes)
        self.mask_v = mask_v
        self.module = None

    @property
    def level_sizes(self):
        return [int(h) * int(w) for h, w in self.spatial_shapes.tolist()]


def _roles(n_text=12, target=(2, 3), anchor=(7, 8), relation=(9, 10)):
    tr = TokenRoles(caption="x", token_ids=list(range(n_text)),
                    tokens=[f"t{i}" for i in range(n_text)])
    r = [Role.OTHER.value] * n_text
    for i in target:
        r[i] = Role.TARGET.value
    for i in anchor:
        r[i] = Role.ANCHOR.value
    for i in relation:
        r[i] = Role.RELATION.value
    tr.roles = r
    return tr


def _probs(n_heads=2, n_text=12, shapes=((4, 4), (2, 2), (1, 1), (1, 1)), seed=0):
    n_vis = sum(h * w for h, w in shapes)
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(n_heads, n_text, n_vis, generator=g)
    return p / p.sum(-1, keepdim=True)


SHAPES = ((4, 4), (2, 2), (1, 1), (1, 1))


def _mk(cond, roles=None, relation="left"):
    cfg = ReallocConfig()
    return Reallocator(cond, cfg, roles or _roles(), relation, "unit-test")


def test_normalise_rows_sums_to_one_and_respects_mask():
    p = torch.rand(3, 10)
    valid = torch.ones(10, dtype=torch.bool)
    valid[-2:] = False
    q = normalise_rows(p, valid)
    assert torch.allclose(q.sum(-1), torch.ones(3), atol=1e-6)
    assert float(q[:, -2:].sum()) == 0.0
    assert torch.isfinite(q).all()


@pytest.mark.parametrize("cond", ["B", "C", "D", "E", "F"])
def test_conditions_are_valid_distributions(cond):
    p = _probs()
    valid = torch.ones(p.shape[-1], dtype=torch.bool)
    probe = _Probe(p.shape[-1], p.shape[1], p.shape[0], SHAPES)
    r = _mk(cond)
    out = r(p, probe)
    if out is None:
        pytest.skip("condition not applicable to this synthetic sample")
    assert out.shape == p.shape
    assert torch.isfinite(out).all()
    assert (out >= 0).all()
    assert torch.allclose(out.sum(-1), torch.ones(out.shape[0], out.shape[1]), atol=1e-5)
    assert out.dtype == p.dtype


def test_condition_A_is_identity():
    p = _probs()
    probe = _Probe(p.shape[-1], p.shape[1], p.shape[0], SHAPES)
    assert _mk("A")(p, probe) is None


def test_condition_B_is_global_sharpening():
    p = _probs()
    probe = _Probe(p.shape[-1], p.shape[1], p.shape[0], SHAPES)
    out = _mk("B")(p, probe)
    expected = normalise_rows(p.clamp_min(0).pow(1.25), torch.ones(p.shape[-1], dtype=torch.bool))
    assert torch.allclose(out, expected, atol=1e-6)
    # sharper => lower entropy
    v = torch.ones(p.shape[-1], dtype=torch.bool)
    assert float(row_entropy(out[0], v).mean()) < float(row_entropy(p[0], v).mean())


def test_condition_C_damps_only_unprotected_sinks():
    p = _probs()
    valid = torch.ones(p.shape[-1], dtype=torch.bool)
    probe = _Probe(p.shape[-1], p.shape[1], p.shape[0], SHAPES)
    out = _mk("C")(p, probe)
    assert out is not None
    # the tokens that were the top-1% sinks before must receive no more mass after

    k = max(1, int(round(0.01 * int(valid.sum()))))
    top = torch.topk(p[0].mean(0)[valid], k).indices
    sink_mask = torch.zeros(p.shape[-1], dtype=torch.bool)
    sink_mask[valid.nonzero().squeeze(-1)[top]] = True
    before = float(p[0][:, sink_mask].sum())
    after = float(out[0][:, sink_mask].sum())
    assert after <= before + 1e-6


def test_no_anchor_skips_relation_reallocation():
    roles = _roles(anchor=())
    p = _probs()
    probe = _Probe(p.shape[-1], p.shape[1], p.shape[0], SHAPES)
    r = _mk("E", roles=roles)
    assert r(p, probe) is None
    assert r.skipped_reason == "relation_not_applicable"


def test_unsupported_relation_skips_relation_reallocation():
    p = _probs()
    probe = _Probe(p.shape[-1], p.shape[1], p.shape[0], SHAPES)
    r = _mk("E", relation="top_left")
    assert r(p, probe) is None
    assert r.skipped_reason == "relation_not_applicable"
    # but role-only must still work
    r2 = _mk("D", relation="top_left")
    assert r2(p, probe) is not None


def test_relation_condition_changes_more_than_role_only():
    p = _probs(seed=3)
    probe = _Probe(p.shape[-1], p.shape[1], p.shape[0], SHAPES)
    d = _mk("D")(p, probe)
    e = _mk("E")(p, probe)
    assert d is not None and e is not None
    assert not torch.allclose(d, e, atol=1e-6)


def test_random_control_is_deterministic_and_differs_from_E():
    p = _probs(seed=5)
    probe = _Probe(p.shape[-1], p.shape[1], p.shape[0], SHAPES)
    f1 = _mk("F")(p, probe)
    f2 = _mk("F")(p, probe)
    e = _mk("E")(p, probe)
    assert torch.equal(f1, f2)
    assert not torch.allclose(f1, e, atol=1e-6)


def test_padding_tokens_keep_zero_attention():
    p = _probs(n_heads=2, n_text=12, shapes=SHAPES)
    n_vis = p.shape[-1]
    mask_v = torch.zeros(1, n_vis, dtype=torch.bool)
    mask_v[0, -5:] = True
    p = p.clone()
    p[..., -5:] = 0.0
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-12)
    probe = _Probe(n_vis, p.shape[1], p.shape[0], SHAPES, mask_v=mask_v)
    for cond in ("B", "C", "D", "E", "F"):
        out = _mk(cond)(p.clone(), probe)
        if out is None:
            continue
        assert float(out[..., -5:].abs().sum()) == 0.0, cond
        assert torch.allclose(out.sum(-1), torch.ones(out.shape[0], out.shape[1]), atol=1e-5)


def test_batch_gt_one_is_rejected():
    p = _probs(n_heads=4)
    probe = _Probe(p.shape[-1], p.shape[1], num_heads=2, shapes=SHAPES)
    with pytest.raises(ValueError):
        _mk("B")(p, probe)


def test_apply_prior_matches_formula():
    p = torch.rand(4, 7)
    p = p / p.sum(-1, keepdim=True)
    prior = torch.rand(7)
    prior = prior / prior.sum()
    valid = torch.ones(7, dtype=torch.bool)
    out = apply_prior(p, prior, 1.0, 1e-6, valid)
    expected = p * (1e-6 + prior)[None, :]
    expected = expected / expected.sum(-1, keepdim=True)
    assert torch.allclose(out, expected, atol=1e-7)
