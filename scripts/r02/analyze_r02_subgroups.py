"""R0.2 — subgroup analysis and figures."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rpds.common import read_csv, read_json, resolve, write_csv, write_json  # noqa: E402
from rpds.reranking import load_r02_config  # noqa: E402

METHOD_COLOR = {"original": "#4c4c4c", "fusion_L5_lam1.0": "#d62728",
                "attention_only_L5": "#1f77b4", "area_only": "#8c6d31",
                "random_attn": "#9467bd"}


def subgroups(cfg, split, out_dir):
    summ = read_json(out_dir / f"test_summary.json") if split == "test" else \
        read_json(out_dir / "validation_decision.json")
    frozen = read_json(out_dir / "frozen_config.json")
    meth = frozen["method"]
    ps = read_json(out_dir / f"per_sample_{split}.json")
    small_thr = float(np.median([p["target_rel_area"] for p in ps]))

    def agg(sub):
        if not sub:
            return {"n": 0}
        o = np.mean([p["orig_top1_hit"] for p in sub])
        n = np.mean([p[f"hit::{meth}"] for p in sub])
        oi = np.mean([p["orig_top1_iou"] for p in sub])
        ni = np.mean([p[f"iou::{meth}"] for p in sub])
        return {"n": len(sub), "orig_top1": float(o), "new_top1": float(n),
                "gain_top1": float(n - o), "orig_iou": float(oi), "new_iou": float(ni),
                "gain_iou": float(ni - oi)}

    groups = {
        "all": ps,
        "parser_ok": [p for p in ps if p["parser_status"] == "ok"],
        "parser_not_ok": [p for p in ps if p["parser_status"] != "ok"],
        "attention_ok": [p for p in ps if p["attention_ok"]],
        "target_tokens_gt0": [p for p in ps if p["n_target_tokens"] > 0],
        "target_tokens_0": [p for p in ps if p["n_target_tokens"] == 0],
        "small_target": [p for p in ps if p["target_rel_area"] <= small_thr],
        "normal_target": [p for p in ps if p["target_rel_area"] > small_thr],
        "orig_success": [p for p in ps if p["orig_top1_hit"] == 1],
        "orig_failure": [p for p in ps if p["orig_top1_hit"] == 0],
        "top5_hit": [p for p in ps if p["top5_hit"] == 1],
        "top5_miss": [p for p in ps if p["top5_hit"] == 0],
        "failure_recoverable": [p for p in ps if p["orig_top1_hit"] == 0 and p["top5_hit"] == 1],
        "failure_unrecoverable": [p for p in ps if p["orig_top1_hit"] == 0 and p["top5_hit"] == 0],
    }
    rows = [{"split": split, "subgroup": k, **agg(v)} for k, v in groups.items()]
    write_csv(out_dir / f"subgroups_{split}.csv", rows)
    write_json(out_dir / f"subgroups_{split}.json", rows)
    print(f"{'subgroup':<24} {'n':>5} {'orig':>7} {'new':>7} {'dTop1':>7} {'dIoU':>7}")
    for r in rows:
        if r["n"] == 0:
            print(f"{r['subgroup']:<24} {0:>5}")
            continue
        print(f"{r['subgroup']:<24} {r['n']:>5} {r['orig_top1']:>7.3f} {r['new_top1']:>7.3f} "
              f"{r['gain_top1']:>+7.3f} {r['gain_iou']:>+7.3f}")
    return rows


def figures(cfg, out_dir):
    vis = out_dir / "visualizations"
    vis.mkdir(parents=True, exist_ok=True)

    # --- Fig 1: all configurations on test ---------------------------------
    rows = [r for r in read_csv(out_dir / "configs_test.csv") if r["kind"] != "random_attn"]
    rows.sort(key=lambda r: float(r["top1"]))
    fig, ax = plt.subplots(figsize=(9, 5))
    names = [r["method"] for r in rows]
    vals = [float(r["top1"]) for r in rows]
    colors = ["#d62728" if n == "fusion_L5_lam1.0" else
              ("#4c4c4c" if n == "original" else "#9aa0a6") for n in names]
    ax.barh(range(len(rows)), vals, color=colors)
    ax.set_yticks(range(len(rows)), names, fontsize=8)
    ax.axvline(float([r for r in rows if r["method"] == "original"][0]["top1"]),
               ls="--", c="#4c4c4c", lw=1)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=7)
    ax.set_xlabel("Top-1 Acc@0.5")
    ax.set_title("Fig.1  R0.2 all configurations on the held-out test split (n=300)")
    fig.tight_layout()
    fig.savefig(vis / "fig1_configs_test.png", dpi=140)
    plt.close(fig)

    # --- Fig 2: null distribution ------------------------------------------
    null = read_json(out_dir / "null_distribution_test.json")
    summ = read_json(out_dir / "test_summary.json")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(null["top1"], bins=20, color="#9467bd", alpha=0.8,
            label=f"random attention (n={len(null['top1'])})")
    ax.axvline(summ["original"]["top1"], c="#4c4c4c", ls="--", lw=1.5,
               label=f"original {summ['original']['top1']:.3f}")
    ax.axvline(summ["reranked"]["top1"], c="#d62728", lw=2,
               label=f"frozen method {summ['reranked']['top1']:.3f}")
    ax.set_xlabel("Top-1 Acc@0.5")
    ax.set_ylabel("# permutations")
    ax.set_title("Fig.2  Random-attention null distribution vs the real attention ordering")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(vis / "fig2_null_distribution.png", dpi=140)
    plt.close(fig)

    # --- Fig 3: transitions ------------------------------------------------
    t = summ["transition"]
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.bar(["fixed\n(wrong→right)", "broken\n(right→wrong)", "both right", "both wrong"],
           [t["fixed"], t["broke"], t["both_correct"], t["both_wrong"]],
           color=["#2ca02c", "#d62728", "#9aa0a6", "#9aa0a6"])
    for i, v in enumerate([t["fixed"], t["broke"], t["both_correct"], t["both_wrong"]]):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_ylabel("# samples")
    ax.set_title("Fig.3  Outcome transitions of the frozen method (test, n=300)")
    fig.tight_layout()
    fig.savefig(vis / "fig3_transitions.png", dpi=140)
    plt.close(fig)
    print("figures written to", vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()
    cfg = load_r02_config(args.config)
    out_dir = resolve(cfg["paths"]["results_dir"])
    subgroups(cfg, args.split, out_dir)
    if args.split == "test":
        figures(cfg, out_dir)


if __name__ == "__main__":
    main()
