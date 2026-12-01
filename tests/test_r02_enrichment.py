"""R0.2 unit tests — area-corrected attention enrichment (requirements 4-8, 13).
"""
import numpy as np
import pytest

from rpds.attention import spatial_prior as sp
from rpds.reranking.enrichment import (box_mask_np, compute_box_evidence,
                                       cxcywh_to_xyxy_np, ranks_of, rank_quality,
                                       sanitize_boxes, xyxy_to_cxcywh_np)

SHAPES = [[4, 4], [2, 2], [1, 1], [1, 1]]     # 22 visual tokens


def _uniform(n):
    return np.full(n, 1.0 / n, dtype=np.float64)


def _coords(shapes=SHAPES):
    c, _, _ = sp.token_coords(shapes)
    return c.cpu().numpy()


def test_box_conversion_round_trip():
    boxes = np.array([[0.5, 0.5, 0.2, 0.1], [0.2, 0.3, 0.05, 0.4]])
    rt = xyxy_to_cxcywh_np(cxcywh_to_xyxy_np(boxes))
    assert np.allclose(boxes, rt, atol=1e-12)


def test_cxcywh_to_xyxy_matches_torch_definition():
    b = np.array([[0.5, 0.4, 0.2, 0.1]])
    xyxy = cxcywh_to_xyxy_np(b)
    assert np.allclose(xyxy, [[0.4, 0.35, 0.6, 0.45]])


def test_uniform_attention_has_zero_enrichment_for_every_box_size():
    """Requirement 8: uniform attention must not favour larger boxes."""
    n = sum(h * w for h, w in SHAPES)
    a = _uniform(n)
    boxes = np.array([
        [0.5, 0.5, 1.0, 1.0],      # everything
        [0.5, 0.5, 0.5, 0.5],      # a quarter
        [0.25, 0.25, 0.3, 0.3],    # single token
    ])
    ev = compute_box_evidence(a, SHAPES, boxes)
    assert np.all(ev.valid)
    assert np.allclose(ev.enrichment, 0.0, atol=1e-6)


def test_concentrated_attention_raises_enrichment():
    n = sum(h * w for h, w in SHAPES)
    coords = _coords()
    a = np.zeros(n)
    inside = box_mask_np(coords, [0.1, 0.1, 0.4, 0.4])
    a[inside] = 1.0 / inside.sum()
    boxes = np.array([[0.25, 0.25, 0.3, 0.3], [0.9, 0.9, 0.1, 0.1]])
    ev = compute_box_evidence(a, SHAPES, boxes)
    assert ev.enrichment[0] > 1.0        # strongly enriched
    assert ev.enrichment[1] < 0.0        # starved


def test_mass_and_token_counts_are_consistent():
    n = sum(h * w for h, w in SHAPES)
    a = np.arange(n, dtype=np.float64)
    a = a / a.sum()
    boxes = np.array([[0.5, 0.5, 1.0, 1.0]])
    ev = compute_box_evidence(a, SHAPES, boxes)
    assert ev.n_tokens[0] == n
    assert abs(ev.mass[0] - 1.0) < 1e-9


def test_empty_box_is_explicitly_invalid_and_finite():
    n = sum(h * w for h, w in SHAPES)
    ev = compute_box_evidence(_uniform(n), SHAPES, np.array([[5.0, 5.0, 0.1, 0.1]]))
    assert ev.valid[0] == np.False_ or ev.valid[0] == False  # noqa: E712
    assert ev.n_tokens[0] == 0
    assert ev.enrichment[0] == -np.inf
    assert np.isfinite(ev.mass[0])


def test_nan_boxes_are_sanitised():
    b = sanitize_boxes(np.array([[np.nan, 0.5, np.nan, 0.2]]))
    assert np.isfinite(b).all()
    assert b[0, 2] > 0 and b[0, 3] > 0


def test_padding_tokens_are_excluded():
    n = sum(h * w for h, w in SHAPES)
    a = _uniform(n)
    mask = np.zeros(n, dtype=bool)
    mask[-3:] = True
    boxes = np.array([[0.5, 0.5, 1.0, 1.0]])
    ev = compute_box_evidence(a, SHAPES, boxes, mask_v=mask)
    assert ev.n_total_tokens == n - 3
    assert ev.n_tokens[0] == n - 3


def test_attention_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_box_evidence(np.ones(5) / 5, SHAPES, np.array([[0.5, 0.5, 0.2, 0.2]]))


def test_ranks_are_stable_and_dense():
    v = np.array([0.5, 0.9, 0.5, 0.1])
    r = ranks_of(v)
    assert r.tolist() == [1, 0, 2, 3]     # ties keep the original relative order
    assert sorted(r.tolist()) == [0, 1, 2, 3]


def test_rank_quality_endpoints():
    assert rank_quality(np.array([0]), 5)[0] == 1.0
    assert rank_quality(np.array([4]), 5)[0] == 0.0
    assert abs(rank_quality(np.array([2]), 5)[0] - 0.5) < 1e-12
