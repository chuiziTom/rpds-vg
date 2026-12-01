"""Attention mass / entropy / relation-consistency metrics."""
import math

import torch

from rpds.attention import spatial_prior as sp
from rpds.attention.reallocation import (effective_token_count, kl_rows, normalise_rows,
                                         row_entropy)


def _grid(n=8):
    coords, _, _ = sp.token_coords([(n, n), (1, 1), (1, 1), (1, 1)])
    return coords[: n * n]


def test_attention_mass_inside_box():
    coords = _grid(8)
    m = torch.zeros(coords.shape[0])
    inside = sp.box_mask(coords, [0.0, 0.0, 0.5, 0.5])
    m[inside] = 1.0 / inside.sum()
    assert abs(float(m[inside].sum()) - 1.0) < 1e-6
    assert abs(float(m[~inside].sum())) < 1e-6


def test_entropy_of_delta_is_zero():
    p = torch.zeros(1, 64)
    p[0, 7] = 1.0
    v = torch.ones(64, dtype=torch.bool)
    assert float(row_entropy(p, v)[0]) == 0.0
    assert abs(float(effective_token_count(p, v)[0]) - 1.0) < 1e-6


def test_entropy_of_uniform_is_log_n():
    n = 64
    p = torch.full((1, n), 1.0 / n)
    v = torch.ones(n, dtype=torch.bool)
    assert abs(float(row_entropy(p, v)[0]) - math.log(n)) < 1e-5
    assert abs(float(effective_token_count(p, v)[0]) - n) < 1e-2


def test_entropy_ignores_padding():
    n = 64
    p = torch.full((1, n), 1.0 / 32)
    p[0, 32:] = 0.0
    v = torch.ones(n, dtype=torch.bool)
    v[32:] = False
    assert abs(float(row_entropy(p, v)[0]) - math.log(32)) < 1e-5


def test_kl_of_identical_distributions_is_zero():
    p = torch.rand(4, 16)
    p = p / p.sum(-1, keepdim=True)
    v = torch.ones(16, dtype=torch.bool)
    kl = kl_rows(p, p.clone(), v)
    assert float(kl.abs().max()) < 1e-6


def test_kl_is_positive_when_distributions_differ():
    p = torch.rand(3, 16)
    p = p / p.sum(-1, keepdim=True)
    q = normalise_rows(p.pow(1.5), torch.ones(16, dtype=torch.bool))
    v = torch.ones(16, dtype=torch.bool)
    kl = kl_rows(p, q, v)
    assert float(kl.min()) >= -1e-6
    assert float(kl.mean()) > 0


def test_relation_consistency_prefers_the_true_direction():
    coords = _grid(8)
    left = sp.box_mask(coords, [0.0, 0.0, 0.2, 1.0])
    right = sp.box_mask(coords, [0.8, 0.0, 1.0, 1.0])
    m_t = torch.zeros(coords.shape[0])
    m_t[left] = 1.0 / left.sum()     # target on the left
    m_a = torch.zeros(coords.shape[0])
    m_a[right] = 1.0 / right.sum()   # anchor on the right

    r_left = sp.relation_consistency(m_t, m_a, coords, "left", 0.02, 0.05)
    r_right = sp.relation_consistency(m_t, m_a, coords, "right", 0.02, 0.05)
    assert r_left > 0.9
    assert r_right < 0.1
    assert r_left > r_right


def test_relation_consistency_vertical():
    coords = _grid(8)
    top = sp.box_mask(coords, [0.0, 0.0, 1.0, 0.2])
    bottom = sp.box_mask(coords, [0.0, 0.8, 1.0, 1.0])
    m_t = torch.zeros(coords.shape[0])
    m_t[top] = 1.0 / top.sum()
    m_a = torch.zeros(coords.shape[0])
    m_a[bottom] = 1.0 / bottom.sum()
    assert sp.relation_consistency(m_t, m_a, coords, "above", 0.02, 0.05) > 0.9
    assert sp.relation_consistency(m_t, m_a, coords, "below", 0.02, 0.05) < 0.1
