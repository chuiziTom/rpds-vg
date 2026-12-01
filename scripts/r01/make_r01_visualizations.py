"""Figures 1-6 for the R0.1 report.  Pure plotting: no model, no GPU."""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from rpds.common import load_config, read_csv, read_json, read_jsonl, resolve  # noqa: E402

COND_ORDER = ["A", "B", "C", "D", "E", "F"]
COND_LABEL = {"A": "A Original", "B": "B Sharpening", "C": "C Sink",
              "D": "D Role-only", "E": "E Role+Relation", "F": "F Random"}
COND_COLOR = {"A": "#4c4c4c", "B": "#8c6d31", "C": "#6b8e23",
              "D": "#1f77b4", "E": "#d62728", "F": "#9467bd"}
FIG = None


def _fig_dir(cfg):
    d = resolve(cfg["paths"]["results_dir"]) / "visualizations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _img(cfg, filename):
    from PIL import Image

    p = resolve(cfg["paths"]["image_dir"]) / filename
    return Image.open(p).convert("RGB")


def _box(ax, box, color, label=None, lw=2.0):
    if box is None:
        return
    x1, y1, x2, y2 = box
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                           edgecolor=color, linewidth=lw, label=label))


# --------------------------------------------------------------------------- #
def figure1(cfg, split):
    """Original attention heatmaps for the three roles + GT boxes."""
    npz = resolve(cfg["paths"]["results_dir"]) / "attention_maps.npz"
    meta_path = npz.with_suffix(".json")
    if not npz.exists():
        print("[fig1] missing attention_maps.npz")
        return
    data = np.load(npz)
    meta = read_json(meta_path)
    case = meta[0]
    fig, axes = plt.subplots(1, 5, figsize=(26, 4.6))
    img = _img(cfg, case["filename"])
    axes[0].imshow(img)
    _box(axes[0], case["gt_target_box"], "#00d000", "GT target")
    _box(axes[0], case.get("gt_anchor_box"), "#00a0ff", "GT anchor")
    axes[0].set_title("Image + GT")
    roles = ["Target", "Anchor", "Relation", "All"]
    for ax, role in zip(axes[1:], roles):
        key = f"{case['sample_key']}|A|{role}"
        if key not in data:
            ax.axis("off")
            continue
        m = data[key]
        ax.imshow(img)
        ax.imshow(m, cmap="jet", alpha=0.55, extent=(0, 1, 1, 0), vmin=0,
                  vmax=float(np.percentile(m, 99.5)))
        _box(ax, case["gt_target_box"], "#00d000")
        _box(ax, case.get("gt_anchor_box"), "#00a0ff")
        ax.set_title(f"{role} tokens (layer 5)")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Fig.1  Original (unedited) attention of {case['sample_key']} — "
                 f"\"{case['caption']}\"", fontsize=11)
    fig.tight_layout()
    out = _fig_dir(cfg) / "fig1_original_attention.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[fig1] {out}")


def figure2(cfg):
    """Before/after: same image, target-token attention under A / D / E / F."""
    npz = resolve(cfg["paths"]["results_dir"]) / "attention_maps.npz"
    meta_path = npz.with_suffix(".json")
    if not npz.exists():
        return
    data = np.load(npz)
    meta = read_json(meta_path)
    picks = [m for m in meta if m["group"] in ("E_fix_A_fail", "A_fix_E_fail")][:2] or meta[:2]
    fig, axes = plt.subplots(len(picks), 4, figsize=(20, 4.4 * len(picks)), squeeze=False)
    for r, case in enumerate(picks):
        img = _img(cfg, case["filename"])
        for c, cond in enumerate(["A", "D", "E", "F"]):
            ax = axes[r][c]
            ax.imshow(img)
            key = f"{case['sample_key']}|{cond}|Target"
            if key in data:
                m = data[key]
                ax.imshow(m, cmap="jet", alpha=0.55, extent=(0, 1, 1, 0),
                          vmin=0, vmax=float(np.percentile(m, 99.5)))
            _box(ax, case["gt_target_box"], "#00d000")
            _box(ax, case.get("gt_anchor_box"), "#00a0ff")
            ax.set_title(f"{COND_LABEL[cond]} — target attention")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Fig.2  Target-token attention before / after reallocation "
                 "(green = GT target, blue = GT anchor)", fontsize=11)
    fig.tight_layout()
    out = _fig_dir(cfg) / "fig2_before_after.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[fig2] {out}")


def figure3(cfg, split):
    csv = resolve(cfg["paths"]["results_dir"]) / f"attention_diagnostics.csv"
    if not csv.exists():
        return
    rows = [r for r in read_csv(csv) if r["condition"] == "A" and r["split"] == split]
    if not rows:
        return
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["role"] not in ("Target", "Anchor", "Relation"):
            continue
        agg[r["role"]][int(r["layer"])].append(r)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    metrics = [("mass_target", "Attention mass inside GT target box"),
               ("mass_anchor", "Attention mass inside GT anchor box"),
               ("mass_nonannotated", "Attention mass outside annotated regions")]
    for ax, (col, title) in zip(axes, metrics):
        for role in ("Target", "Anchor", "Relation"):
            layers = sorted(agg[role])
            vals = [np.mean([float(x[col]) for x in agg[role][l]]) for l in layers]
            ax.plot(layers, vals, marker="o", label=role)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("HCA layer index")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Fig.3  Layer-wise role attention mass (condition A, original model)",
                 fontsize=11)
    fig.tight_layout()
    out = _fig_dir(cfg) / "fig3_layer_mass.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[fig3] {out}")


def figure4(cfg, split):
    csv = resolve(cfg["paths"]["results_dir"]) / "attention_diagnostics.csv"
    if not csv.exists():
        return
    rows = [r for r in read_csv(csv) if r["condition"] == "A" and r["split"] == split
            and r["role"] in ("Target", "Anchor")]
    if not rows:
        return
    layers = sorted({int(r["layer"]) for r in rows})
    heads = sorted({int(r["head"]) for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
    for ax, col in zip(axes, ("mass_target", "mass_anchor", "entropy")):
        mat = np.zeros((len(layers), len(heads)))
        for i, l in enumerate(layers):
            for j, h in enumerate(heads):
                v = [float(r[col]) for r in rows
                     if int(r["layer"]) == l and int(r["head"]) == h]
                mat[i, j] = np.mean(v) if v else np.nan
        im = ax.imshow(mat, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(heads)), [f"H{h}" for h in heads])
        ax.set_yticks(range(len(layers)), [f"L{l}" for l in layers])
        ax.set_title(col, fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Fig.4  Head specialisation (target/anchor roles, condition A)",
                 fontsize=11)
    fig.tight_layout()
    out = _fig_dir(cfg) / "fig4_head_difference.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[fig4] {out}")


def figure5(cfg, split):
    summ = resolve(cfg["paths"]["results_dir"]) / f"summary_{split}.json"
    if not summ.exists():
        return
    s = read_json(summ)
    table = {r["condition"]: r for r in s["main_table"]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (col, title) in zip(axes, (("top1", "Top-1 Acc@0.5"),
                                       ("top5", "Top-5 Acc@0.5"),
                                       ("mean_iou", "Mean IoU of Top-1 box"))):
        conds = [c for c in COND_ORDER if c in table]
        vals = [table[c][col] for c in conds]
        ax.bar(range(len(conds)), vals, color=[COND_COLOR[c] for c in conds])
        ax.set_xticks(range(len(conds)), conds)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle(f"Fig.5  A-F comparison on the held-out {split} split "
                 f"(n={s['n_samples']})", fontsize=11)
    fig.tight_layout()
    out = _fig_dir(cfg) / f"fig5_performance_{split}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[fig5] {out}")


def figure6(cfg, split):
    csv = resolve(cfg["paths"]["results_dir"]) / f"stratified_metrics_{split}.csv"
    if not csv.exists():
        return
    rows = read_csv(csv)
    strata = [s for s in dict.fromkeys(r["stratum"] for r in rows)
              if s not in ("baseline_success", "baseline_failure")]
    if not strata:
        return
    fig, axes = plt.subplots(1, len(strata), figsize=(4.2 * len(strata), 4.0), squeeze=False)
    for ax, st in zip(axes[0], strata):
        vals = {r["condition"]: float(r["top1"]) for r in rows if r["stratum"] == st}
        n = next(r["n"] for r in rows if r["stratum"] == st)
        conds = [c for c in COND_ORDER if c in vals]
        ax.bar(range(len(conds)), [vals[c] for c in conds],
               color=[COND_COLOR[c] for c in conds])
        ax.set_xticks(range(len(conds)), conds)
        ax.set_title(f"{st} (n={n})", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, max(0.6, max(vals.values()) * 1.25 if vals else 0.6))
    fig.suptitle(f"Fig.6  Stratified Top-1 (condition A-F, split={split})", fontsize=11)
    fig.tight_layout()
    out = _fig_dir(cfg) / f"fig6_strata_{split}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[fig6] {out}")


def figure7(cfg):
    """Qualitative success/failure panel: 5 cases per quadrant."""
    npz = resolve(cfg["paths"]["results_dir"]) / "attention_maps.npz"
    meta_path = npz.with_suffix(".json")
    if not meta_path.exists():
        return
    meta = read_json(meta_path)
    groups = ("E_fix_A_fail", "A_fix_E_fail", "both_success", "both_fail")
    fig, axes = plt.subplots(len(groups), 5, figsize=(22, 4.0 * len(groups)), squeeze=False)
    for r, g in enumerate(groups):
        cases = [m for m in meta if m["group"] == g][:5]
        for c in range(5):
            ax = axes[r][c]
            if c >= len(cases):
                ax.axis("off")
                continue
            case = cases[c]
            ax.imshow(_img(cfg, case["filename"]))
            _box(ax, case["gt_target_box"], "#00d000")
            _box(ax, case.get("gt_anchor_box"), "#00a0ff")
            ax.set_title(f"{case['sample_key'].split(':')[1][:22]}\n"
                         f"{case['parsed_relation']}", fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Fig.7  Qualitative cases (rows: E fixes A / A fixes E / both correct / "
                 "both wrong). Green = GT target, blue = GT anchor", fontsize=11)
    fig.tight_layout()
    out = _fig_dir(cfg) / "fig7_cases.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[fig7] {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    cfg = load_config(args.config)
    figure1(cfg, args.split)
    figure2(cfg)
    # figures 3-4 come from the val diagnostic pass (the only split with a
    # full 6-layer diagnostic sweep)
    figure3(cfg, "val")
    figure4(cfg, "val")
    figure5(cfg, args.split)
    figure6(cfg, args.split)
    figure7(cfg)


if __name__ == "__main__":
    main()
