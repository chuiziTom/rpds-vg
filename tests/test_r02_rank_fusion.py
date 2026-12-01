"""R0.2 unit tests - rank fusion, controls and the random null (requirements 9-13).
"""
import numpy as np

from rpds.reranking.enrichment import BoxEvidence
from rpds.reranking.rank_fusion import (K, Method, apply_method, method_grid,
                                        random_null_methods)


def _ev(enrich, mass=None, ntok=None, layer=4):
    k = len(enrich)
    return {layer: BoxEvidence(
        mass=np.asarray(mass if mass is not None else np.abs(enrich) + 0.1, dtype=float),
        n_tokens=np.asarray(ntok if ntok is not None else np.full(k, 5), dtype=int),
        enrichment=np.asarray(enrich, dtype=float),
        valid=np.ones(k, dtype=bool),
        n_total_tokens=100,
    )}


def test_original_order_is_the_model_order():
    order = apply_method(Method("original"), _ev([3.0, 1.0, 2.0, 0.0, -1.0]), "s")
    assert order.tolist() == [0, 1, 2, 3, 4]


def test_attention_only_orders_by_enrichment():
    ev = _ev([0.1, 2.5, -1.0, 0.4, 3.0])
    order = apply_method(Method("attention_only", layer=4), ev, "s")
    assert order.tolist() == [4, 1, 3, 0, 2]


def test_area_only_uses_token_count_not_attention():
    ev = _ev([5.0, 0.0, 0.0, 0.0, 0.0], ntok=[3, 50, 10, 1, 7])
    order = apply_method(Method("area_only", layer=4), ev, "s")
    assert order.tolist() == [1, 2, 4, 0, 3]


def test_fusion_lambda_zero_equals_original():
    ev = _ev([9.0, -9.0, 3.0, 1.0, 0.0])
    order = apply_method(Method("fusion", layer=4, lam=0.0), ev, "s")
    assert order.tolist() == [0, 1, 2, 3, 4]


def test_fusion_with_attention_agreeing_keeps_order():
    ev = _ev([4.0, 3.0, 2.0, 1.0, 0.0])
    order = apply_method(Method("fusion", layer=4, lam=1.0), ev, "s")
    assert order.tolist() == [0, 1, 2, 3, 4]


def test_fusion_with_reversed_attention_respects_ties_and_lambda():
    ev = _ev([0.0, 1.0, 2.0, 3.0, 4.0])
    order = apply_method(Method("fusion", layer=4, lam=1.0), ev, "s")
    assert order.tolist() == [0, 1, 2, 3, 4]
    order2 = apply_method(Method("fusion", layer=4, lam=1.5), ev, "s")
    assert order2.tolist() == [4, 3, 2, 1, 0]


def test_ties_keep_original_order():
    ev = _ev([1.0, 1.0, 1.0, 1.0, 1.0])
    order = apply_method(Method("fusion", layer=4, lam=1.0), ev, "s")
    assert order.tolist() == [0, 1, 2, 3, 4]


def test_reranking_is_a_permutation_of_the_same_candidates():
    ev = _ev([3.0, -2.0, 0.5, 0.0, 1.5])
    for m in method_grid([4, 5], [0.25, 0.5, 1.0]):
        src = ev if m.layer == 4 else {5: ev[4]}
        order = apply_method(m, src, "sample-x")
        assert sorted(order.tolist()) == list(range(K))


def test_random_control_is_reproducible():
    ev = _ev([3.0, 1.0, 2.0, 0.0, -1.0])
    a = apply_method(Method("fusion", layer=4, lam=0.5, perm_seed=7), ev, "s1")
    b = apply_method(Method("fusion", layer=4, lam=0.5, perm_seed=7), ev, "s1")
    assert a.tolist() == b.tolist()


def test_random_control_only_permutes_the_assignment():
    enrich = np.array([3.0, 1.0, 2.0, 0.0, -1.0])
    ev = _ev(enrich)
    seen = {tuple(apply_method(Method("fusion", layer=4, lam=0.5, perm_seed=s), ev, "s").tolist())
            for s in range(20)}
    assert len(seen) > 1
    real = apply_method(Method("fusion", layer=4, lam=0.5), ev, "s")
    assert real.tolist() == apply_method(Method("fusion", layer=4, lam=0.5), ev, "s").tolist()


def test_random_null_methods_count_and_names():
    ms = random_null_methods(5, 0.5, 100)
    assert len(ms) == 100
    assert len({m.name for m in ms}) == 100
    assert all(m.kind == "fusion" and m.perm_seed is not None for m in ms)


def test_invalid_box_is_ranked_last_under_attention():
    ev = {4: BoxEvidence(mass=np.array([0.1, 0.2, 0.3, 0.1, 0.1]),
                         n_tokens=np.array([5, 5, 5, 0, 5]),
                         enrichment=np.array([0.5, 1.0, 2.0, -np.inf, 0.0]),
                         valid=np.array([True, True, True, False, True]),
                         n_total_tokens=100)}
    order = apply_method(Method("attention_only", layer=4), ev, "s")
    assert order[-1] == 3


def test_method_names_are_unique_in_the_grid():
    grid = method_grid([4, 5], [0.25, 0.5, 1.0], head=2)
    assert len({m.name for m in grid}) == len(grid)
