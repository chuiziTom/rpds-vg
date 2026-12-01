"""Visual-token geometry, relation direction and prior construction.

Covers task-book unit-test requirements 3, 8, 9 and the padding/geometry parts
of 4 and 5.
"""
import torch

from rpds.attention import spatial_prior as sp


def test_multiscale_token_mapping_matches_flatten_order():
    """Token i of level l must correspond to row-major (iy, ix) of that level."""
    shapes = [(2, 3), (1, 2), (1, 1), (1, 1)]
    coords, level_ids, sizes = sp.token_coords(shapes)
    assert sizes == [6, 2, 1, 1]
    assert coords.shape == (10, 2)

    # level 0: 2 rows x 3 cols, x fastest
    expected_x = [(j + 0.5) / 3 for j in range(3)] * 2
    expected_y = [0.25] * 3 + [0.75] * 3
    assert torch.allclose(coords[:6, 0], torch.tensor(expected_x))
    assert torch.allclose(coords[:6, 1], torch.tensor(expected_y))
    # level 1 is 1x2
    assert torch.allclose(coords[6:8, 0], torch.tensor([0.25, 0.75]))
    assert torch.allclose(coords[6:8, 1], torch.tensor([0.5, 0.5]))
    assert level_ids.tolist() == [0] * 6 + [1] * 2 + [2] + [3]


def test_token_coords_sum_matches_spatial_shapes():
    shapes = [(94, 167), (47, 84), (24, 42), (12, 21)]
    coords, _, sizes = sp.token_coords(shapes)
    assert coords.shape[0] == sum(h * w for h, w in shapes) == 20906


def test_box_mask_picks_centres():
    coords, _, _ = sp.token_coords([(10, 10), (1, 1), (1, 1), (1, 1)])
    m = sp.box_mask(coords, [0.2, 0.2, 0.4, 0.4])
    assert m.sum() == 4  # 2x2 cells at x,y in {0.25,0.35}
    picked = coords[m]
    assert picked[:, 0].min() > 0.2 and picked[:, 0].max() < 0.4


def _grid(n=8):
    coords, _, _ = sp.token_coords([(n, n), (1, 1), (1, 1), (1, 1)])
    return coords[: n * n]


def _idx_at(coords, xy):
    t = torch.tensor(xy, dtype=coords.dtype)
    return int(torch.argmin(((coords - t) ** 2).sum(-1)))


def test_left_prior_favours_target_left_of_anchor():
    """A target token left of the anchor must score higher under `left`."""
    coords = _grid(8)
    # anchor distribution concentrated in the middle column (x ~ 0.4375)
    w = torch.zeros(coords.shape[0])
    mid = (coords[:, 0] > 0.4) & (coords[:, 0] < 0.5)
    w[mid] = 1.0 / mid.sum()
    c = sp.relation_apply(w, coords, "left", margin=0.02, temperature=0.05)
    i_left = _idx_at(coords, [0.06, 0.5])
    i_right = _idx_at(coords, [0.94, 0.5])
    assert c[i_left] > 0.9
    assert c[i_right] < 0.1
    assert c[i_left] > c[i_right]


def test_right_prior_is_the_mirror_of_left():
    coords = _grid(8)
    w = torch.zeros(coords.shape[0])
    mid = (coords[:, 0] > 0.4) & (coords[:, 0] < 0.5)
    w[mid] = 1.0 / mid.sum()
    c = sp.relation_apply(w, coords, "right", margin=0.02, temperature=0.05)
    i_right = _idx_at(coords, [0.94, 0.5])
    i_left = _idx_at(coords, [0.06, 0.5])
    assert c[i_right] > 0.9
    assert c[i_right] > c[i_left]


def test_above_below_not_inverted():
    coords = _grid(8)
    # anchor in the middle row (y ~ 0.4375)
    w = torch.zeros(coords.shape[0])
    mid = (coords[:, 1] > 0.4) & (coords[:, 1] < 0.5)
    w[mid] = 1.0 / mid.sum()

    c_above = sp.relation_apply(w, coords, "above", margin=0.02, temperature=0.05)
    i_top = _idx_at(coords, [0.5, 0.06])
    i_bot = _idx_at(coords, [0.5, 0.94])
    # "target above the anchor" -> tokens above the anchor are compatible
    assert c_above[i_top] > 0.9
    assert c_above[i_bot] < 0.1

    c_below = sp.relation_apply(w, coords, "below", margin=0.02, temperature=0.05)
    assert c_below[i_bot] > 0.9
    assert c_below[i_top] < 0.1


def test_relation_apply_transpose_is_matrix_transpose():
    coords = _grid(6)
    w = torch.rand(coords.shape[0])
    w = w / w.sum()
    fwd = sp.relation_apply(w, coords, "left", 0.02, 0.05)
    _axis, sign = sp._REL_SIGN["left"]
    s = coords[:, 0] * sign
    K = torch.sigmoid((s[None, :] - s[:, None] - 0.02) / 0.05)
    assert torch.allclose(fwd, K @ w, atol=1e-6)

    w2 = torch.rand(coords.shape[0])
    w2 = w2 / w2.sum()
    tr = sp.relation_apply(w2, coords, "left", 0.02, 0.05, transpose=True)
    assert torch.allclose(tr, K.transpose(0, 1) @ w2, atol=1e-6)


def test_unsupported_relation_raises():
    coords = _grid(4)
    w = torch.ones(coords.shape[0]) / coords.shape[0]
    for rel in ("top_left", "near", "front", "between", "none"):
        try:
            sp.relation_apply(w, coords, rel, 0.02, 0.05)
        except ValueError:
            continue
        raise AssertionError(f"{rel} should be rejected")


def test_combine_role_relation_distributions_normalised():
    coords = _grid(8)
    m_t = torch.rand(coords.shape[0]).clamp_min(0)
    m_a = torch.rand(coords.shape[0]).clamp_min(0)
    m_t = m_t / m_t.sum()
    m_a = m_a / m_a.sum()
    p_t, p_a, p_r = sp.combine_role_relation(m_t, m_a, coords, "left", 0.02, 0.05, 1.0, 1e-6)
    for t in (p_t, p_a, p_r):
        assert torch.isfinite(t).all()
        assert abs(float(t.sum()) - 1.0) < 1e-5
        assert (t >= 0).all()


def test_role_prior_respects_valid_mask():
    probs = torch.rand(3, 10)
    probs = probs / probs.sum(-1, keepdim=True)
    valid = torch.ones(10, dtype=torch.bool)
    valid[-2:] = False
    m = sp.role_prior(probs, [0, 1], valid)
    assert m[-2:].sum() == 0
    assert abs(float(m.sum()) - 1.0) < 1e-6


def test_random_permutation_is_deterministic():
    a = sp.random_permutation(1000, 12345)
    b = sp.random_permutation(1000, 12345)
    c = sp.random_permutation(1000, 12346)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    assert sorted(a.tolist()) == list(range(1000))
