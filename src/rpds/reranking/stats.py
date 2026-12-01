"""Paired statistics for R0.2 (bootstrap, exact McNemar, permutation test)."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def paired_bootstrap(original: Sequence[float], reranked: Sequence[float],
                     n_boot: int = 4000, seed: int = 20261202) -> Dict:
    a = np.asarray(original, dtype=float)
    b = np.asarray(reranked, dtype=float)
    d = b - a
    n = len(d)
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return {
        "n": int(n), "n_boot": int(n_boot),
        "mean_diff": float(d.mean()),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "p_boot_le0": float((means <= 0).mean()),
    }


def mcnemar_exact(original_hits: Sequence[int], reranked_hits: Sequence[int]) -> Dict:
    """Exact McNemar test on the discordant pairs (binomial, p=0.5)."""
    from scipy.stats import binomtest

    a = np.asarray(original_hits, dtype=int)
    b = np.asarray(reranked_hits, dtype=int)
    fixed = int(((a == 0) & (b == 1)).sum())     # original wrong -> reranked right
    broke = int(((a == 1) & (b == 0)).sum())     # original right -> reranked wrong
    n = fixed + broke
    if n == 0:
        return {"n_fixed": fixed, "n_broke": broke, "n_discordant": 0, "p_value": 1.0}
    p = binomtest(fixed, n, 0.5, alternative="two-sided").pvalue
    return {"n_fixed": fixed, "n_broke": broke, "n_discordant": n, "p_value": float(p)}


def paired_permutation(original: Sequence[float], reranked: Sequence[float],
                       n_perm: int = 10000, seed: int = 20261202) -> Dict:
    a = np.asarray(original, dtype=float)
    b = np.asarray(reranked, dtype=float)
    d = b - a
    if len(d) == 0:
        return {"p_value": 1.0}
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    return {"p_value": float((perm >= obs).mean()), "n_perm": int(n_perm),
            "observed_mean_diff": float(d.mean())}


def transition_table(original_hits: Sequence[int], reranked_hits: Sequence[int],
                     top5_hits: Sequence[int] = None) -> Dict:
    a = np.asarray(original_hits, dtype=int)
    b = np.asarray(reranked_hits, dtype=int)
    out = {
        "fixed": int(((a == 0) & (b == 1)).sum()),
        "broke": int(((a == 1) & (b == 0)).sum()),
        "both_correct": int(((a == 1) & (b == 1)).sum()),
        "both_wrong": int(((a == 0) & (b == 0)).sum()),
    }
    if top5_hits is not None:
        t5 = np.asarray(top5_hits, dtype=int)
        out["recoverable_failures"] = int(((a == 0) & (t5 == 1)).sum())
        out["unrecoverable_failures"] = int(((a == 0) & (t5 == 0)).sum())
        out["n_original_failures"] = int((a == 0).sum())
    return out
