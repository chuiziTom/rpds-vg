"""R0.2 unit tests - evidence collector (requirements 1-3), statistics and GT guard.
"""
import numpy as np
import pytest
import torch

from rpds.attention.capture import hca_modules
from rpds.reranking.evidence import EvidenceCollector
from rpds.reranking import stats as st


class _Probe:
    def __init__(self, tag, n_heads=4, n_visual=22, shapes=((4, 4), (2, 2), (1, 1), (1, 1)),
                 mask_v=None):
        self.tag = tag
        self.bsz = 1
        self.num_heads = n_heads
        self.n_text = 6
        self.n_visual = n_visual
        self.spatial_shapes = torch.tensor(shapes)
        self.mask_v = mask_v
        self.module = None


def _probs(n_heads=4, n_text=6, n_visual=22, seed=0):
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(n_heads, n_text, n_visual, generator=g)
    return p / p.sum(-1, keepdim=True)


def test_collector_keeps_only_the_requested_layers():
    c = EvidenceCollector([1, 2], layers=(4, 5), head=2)
    p = _probs()
    c(p, _Probe("enc_fusion_3"))          # ignored
    c(p, _Probe("enc_fusion_4"))          # kept
    c(p, _Probe("enc_fusion_5"))          # kept
    assert sorted(c.bundle.layers) == [4, 5]
    assert c.calls["enc_fusion_3"] == 1 and c.calls["enc_fusion_4"] == 1


def test_collector_uses_head_2_and_only_target_tokens():
    c = EvidenceCollector([1, 2], layers=(4,), head=2)
    p = _probs()
    c(p, _Probe("enc_fusion_4"))
    expected = p[2][[1, 2]].mean(dim=0).numpy()
    expected = expected / expected.sum()
    got = c.bundle.get(4).vector
    assert np.allclose(got, expected, atol=1e-6)
    assert c.bundle.get(4).head == 2


def test_collector_vector_is_a_distribution():
    c = EvidenceCollector([1], layers=(4,), head=2)
    c(_probs(), _Probe("enc_fusion_4"))
    v = c.bundle.get(4).vector
    assert abs(float(v.sum()) - 1.0) < 1e-5
    assert np.isfinite(v).all()


def test_collector_reports_missing_target_tokens():
    c = EvidenceCollector([], layers=(4,), head=2)
    c(_probs(), _Probe("enc_fusion_4"))
    assert c.bundle.status == "no_target_tokens"
    assert not c.bundle.ok


def test_collector_reports_missing_head():
    c = EvidenceCollector([1], layers=(4,), head=3)
    c(_probs(n_heads=2), _Probe("enc_fusion_4", n_heads=2))
    assert c.bundle.status == "head_missing"


def test_collector_respects_padding_mask():
    n = 22
    mask = torch.zeros(1, n, dtype=torch.bool)
    mask[0, -4:] = True
    c = EvidenceCollector([1], layers=(4,), head=2)
    c(_probs(), _Probe("enc_fusion_4", mask_v=mask))
    v = c.bundle.get(4).vector
    assert np.allclose(v[-4:], 0.0)
    assert abs(float(v.sum()) - 1.0) < 1e-5


def test_collector_does_not_modify_attention():
    c = EvidenceCollector([1], layers=(4,), head=2)
    p = _probs()
    out = c(p.clone(), _Probe("enc_fusion_4"))
    assert out is None


def test_spatial_shapes_recorded():
    c = EvidenceCollector([1], layers=(4,), head=2)
    c(_probs(), _Probe("enc_fusion_4"))
    ev = c.bundle.get(4)
    assert ev.spatial_shapes == [[4, 4], [2, 2], [1, 1], [1, 1]]
    assert sum(ev.level_sizes) == ev.n_visual


def test_bootstrap_and_permutation_are_sane():
    a = [1, 0, 1, 0, 1, 0, 1, 0]
    b = [1, 1, 1, 0, 1, 1, 1, 0]
    bs = st.paired_bootstrap(a, b, n_boot=500)
    assert bs["mean_diff"] == pytest.approx(0.25)
    assert bs["ci_lo"] <= bs["mean_diff"] <= bs["ci_hi"]
    pm = st.paired_permutation(a, b, n_perm=500)
    assert 0.0 <= pm["p_value"] <= 1.0


def test_mcnemar_counts_direction():
    a = [0, 0, 0, 1, 1, 1]
    b = [1, 1, 1, 0, 0, 0]
    m = st.mcnemar_exact(a, b)
    assert m["n_fixed"] == 3 and m["n_broke"] == 3
    assert m["p_value"] > 0.5


def test_transition_table_and_recoverable_failures():
    a = [0, 0, 1, 1]
    b = [1, 0, 1, 0]
    t5 = [1, 0, 1, 1]
    t = st.transition_table(a, b, t5)
    assert t["fixed"] == 1 and t["broke"] == 1
    assert t["recoverable_failures"] == 1 and t["unrecoverable_failures"] == 1


def test_gt_never_imported_by_inference_modules():
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for rel in ("scripts/r02/run_r02_inference.py",
                "src/rpds/reranking/evidence.py",
                "src/rpds/reranking/enrichment.py",
                "src/rpds/reranking/rank_fusion.py"):
        src = (root / rel).read_text()
        assert not re.search(r"anchor_matching|gt_roles|annotation_val|annotation_test|_odvg",
                             src), rel
