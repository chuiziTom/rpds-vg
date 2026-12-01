"""Phase 3 analysis: metrics, paired statistics and stratified results.

Reads the GT-free prediction dumps produced by
``run_attention_reallocation.py`` and *only here* joins them with ground truth.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import (load_config, read_csv, read_json, read_jsonl, resolve, write_csv,
                         write_json)
from rpds.attention.gt_roles import gt_roles
from rpds.evaluation.selection import sample_metrics as _sample_metrics
from rpds.language.rule_parser import parse_instruction

COND_ORDER = ["A", "B", "C", "D", "E", "F"]
COND_NAMES = {"A": "Original", "B": "GlobalSharpen", "C": "SinkSuppress",
              "D": "RoleOnly", "E": "RoleRelation", "F": "RandomRelation"}


# --------------------------------------------------------------------------- #
def load_gt_map(annotation_path):
    out = collections.defaultdict(list)
    for r in read_jsonl(annotation_path):
        out[r["filename"]].append(r)
    return out


def pick_gt(rows, caption):
    for r in rows:
        if r["grounding"]["caption"] == caption:
            return r
    return rows[0]


def sample_metric(top5_boxes, gt_cxcywh):
    return _sample_metrics(top5_boxes, gt_cxcywh)


# --------------------------------------------------------------------------- #
# paired statistics
# --------------------------------------------------------------------------- #
def paired_bootstrap(a, b, n_boot=4000, seed=20261201):
    """Paired bootstrap of mean(b) - mean(a) over samples."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = len(d)
    if n == 0:
        return None
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return {
        "mean_diff": float(d.mean()),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "n": int(n),
        "n_boot": int(n_boot),
    }


def sign_test(a, b):
    from scipy.stats import binomtest

    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    pos = int((d > 0).sum())
    neg = int((d < 0).sum())
    ties = int((d == 0).sum())
    n = pos + neg
    if n == 0:
        return {"n_pos": 0, "n_neg": 0, "n_tie": ties, "sign_p_value": 1.0}
    res = binomtest(pos, n, 0.5, alternative="two-sided")
    return {"n_pos": pos, "n_neg": neg, "n_tie": ties, "sign_p_value": float(res.pvalue)}


def permutation_test(a, b, n_perm=10000, seed=20261201):
    """Two-sided sign-flip permutation test on the paired mean difference."""
    rng = np.random.default_rng(seed)
    d = np.asarray(b, float) - np.asarray(a, float)
    if len(d) == 0:
        return {"perm_p_value": 1.0}
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    return {"perm_p_value": float((perm >= obs).mean()), "n_perm": int(n_perm)}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = resolve(cfg["paths"]["results_dir"])
    manifest = {r["sample_key"]: r for r in
                read_jsonl(out_dir / "manifests" / f"{args.split}.jsonl")}
    img_dir = resolve(cfg["paths"]["image_dir"])
    ann = resolve(cfg["paths"]["annotation_val" if args.split == "val" else "annotation_test"])
    gt_map = load_gt_map(ann)

    preds = read_jsonl(out_dir / f"predictions_{args.split}{args.tag}.jsonl")
    per_cond = collections.defaultdict(dict)
    for p in preds:
        per_cond[p["condition"]][p["sample_key"]] = p

    # ---- per-sample metrics --------------------------------------------- #
    gt_info = {}
    for key, m in manifest.items():
        rec = pick_gt(gt_map[m["filename"]], m["caption"])
        parsed = parse_instruction(m["caption"])
        g = gt_roles(rec, parsed)
        rel = (parsed.anchors[0].target_relative_to_anchor
               if len(parsed.anchors) == 1 else None)
        gt_info[key] = {"cxcywh": g["target_box_cxcywh"], "roles": g,
                        "stratum": m["stratum"], "parse_status": parsed.parse_status,
                        "parsed_relation": rel,
                        "gt_relation": g["anchor_relation_gt"],
                        "gt_relation_tf": g["relation_target_frame"],
                        "target_area": (g["target_box_xyxy"][2] - g["target_box_xyxy"][0])
                        * (g["target_box_xyxy"][3] - g["target_box_xyxy"][1]),
                        "n_regions": g["n_regions"]}

    rows = []
    for cond, samples in per_cond.items():
        for key, p in samples.items():
            if key not in gt_info:
                continue
            mt = sample_metric(json.loads(p["top5_boxes"]), gt_info[key]["cxcywh"])
            rows.append({
                "sample_key": key, "split": args.split, "condition": cond,
                "condition_name": COND_NAMES[cond],
                "stratum": gt_info[key]["stratum"],
                "parse_status": gt_info[key]["parse_status"],
                "parsed_relation": gt_info[key]["parsed_relation"] or "none",
                "gt_relation": gt_info[key]["gt_relation"],
                "relation_applicable": int(gt_info[key]["parsed_relation"] in
                                           ("left", "right", "above", "below")),
                "baseline_hit": None,
                "applied": p.get("applied", ""),
                "latency_ms": p["latency_ms"],
                "target_rel_area": gt_info[key]["target_area"],
                "n_gt_regions": gt_info[key]["n_regions"],
                **mt,
            })
    base_hit = {r["sample_key"]: r["top1_hit"] for r in rows if r["condition"] == "A"}
    for r in rows:
        r["baseline_hit"] = base_hit.get(r["sample_key"])

    write_csv(out_dir / f"per_sample_metrics_{args.split}{args.tag}.csv", rows)

    # ---- aggregate ------------------------------------------------------- #
    table = []
    for cond in COND_ORDER:
        rs = [r for r in rows if r["condition"] == cond]
        if not rs:
            continue
        lat = np.array([r["latency_ms"] for r in rs], float)
        table.append({
            "condition": cond, "name": COND_NAMES[cond], "n": len(rs),
            "top1": float(np.mean([r["top1_hit"] for r in rs])),
            "top5": float(np.mean([r["top5_hit"] for r in rs])),
            "mean_iou": float(np.mean([r["top1_iou"] for r in rs])),
            "mean_best_iou_top5": float(np.mean([r["best_top5_iou"] for r in rs])),
            "latency_ms": float(lat.mean()),
            "latency_ms_p50": float(np.percentile(lat, 50)),
            "n_applied": int(sum(1 for r in rs if str(r["applied"]) == "True")),
        })

    # ---- paired comparisons ---------------------------------------------- #
    def series(cond, col):
        d = {r["sample_key"]: r[col] for r in rows if r["condition"] == cond}
        keys = [k for k in manifest if k in d]
        return keys, np.array([d[k] for k in keys], float)

    comparisons = []
    for base, other in [("A", "B"), ("A", "C"), ("A", "D"), ("A", "E"), ("A", "F"),
                        ("E", "F"), ("E", "D"), ("E", "B"), ("E", "C")]:
        if base not in per_cond or other not in per_cond:
            continue
        for col in ("top1_hit", "top5_hit", "top1_iou"):
            k1, a = series(base, col)
            k2, b = series(other, col)
            common = [k for k in k1 if k in set(k2)]
            ia = {k: v for k, v in zip(k1, a)}
            ib = {k: v for k, v in zip(k2, b)}
            av = np.array([ia[k] for k in common], float)
            bv = np.array([ib[k] for k in common], float)
            bs = paired_bootstrap(av, bv)
            st = sign_test(av, bv)
            pm = permutation_test(av, bv)
            comparisons.append({
                "comparison": f"{other} vs {base}", "metric": col, **bs, **st, **pm,
            })

    # ---- stratified ------------------------------------------------------ #
    strata = []
    for stratum in sorted({r["stratum"] for r in rows}):
        for cond in COND_ORDER:
            rs = [r for r in rows if r["condition"] == cond and r["stratum"] == stratum]
            if not rs:
                continue
            strata.append({
                "stratum": stratum, "condition": cond, "n": len(rs),
                "top1": float(np.mean([r["top1_hit"] for r in rs])),
                "top5": float(np.mean([r["top5_hit"] for r in rs])),
                "mean_iou": float(np.mean([r["top1_iou"] for r in rs])),
            })
    # relation-specific stratum
    rel_rows = [r for r in rows if r["relation_applicable"] == 1]
    for cond in COND_ORDER:
        rs = [r for r in rel_rows if r["condition"] == cond]
        if not rs:
            continue
        strata.append({
            "stratum": "relation_applicable", "condition": cond, "n": len(rs),
            "top1": float(np.mean([r["top1_hit"] for r in rs])),
            "top5": float(np.mean([r["top5_hit"] for r in rs])),
            "mean_iou": float(np.mean([r["top1_iou"] for r in rs])),
        })
    # small-target subgroup (threshold from the split summary)
    ss = resolve(cfg["paths"]["results_dir"]) / "split_summary.json"
    small_thr = read_json(ss)["small_target_threshold_rel_area"] if ss.exists() else 0.0008
    for cond in COND_ORDER:
        rs = [r for r in rows if r["condition"] == cond and r["target_rel_area"] <= small_thr]
        if not rs:
            continue
        strata.append({
            "stratum": "small_target", "condition": cond, "n": len(rs),
            "top1": float(np.mean([r["top1_hit"] for r in rs])),
            "top5": float(np.mean([r["top5_hit"] for r in rs])),
            "mean_iou": float(np.mean([r["top1_iou"] for r in rs])),
        })
    # baseline success / failure splits
    for split_name, want in (("baseline_success", 1), ("baseline_failure", 0)):
        for cond in COND_ORDER:
            rs = [r for r in rows if r["condition"] == cond and r["baseline_hit"] == want]
            if not rs:
                continue
            strata.append({
                "stratum": split_name, "condition": cond, "n": len(rs),
                "top1": float(np.mean([r["top1_hit"] for r in rs])),
                "top5": float(np.mean([r["top5_hit"] for r in rs])),
                "mean_iou": float(np.mean([r["top1_iou"] for r in rs])),
            })
    write_csv(out_dir / f"stratified_metrics_{args.split}{args.tag}.csv", strata)
    write_csv(out_dir / f"paired_metrics_{args.split}{args.tag}.csv", comparisons)

    # ---- attention side stats ------------------------------------------- #
    att_stats = None
    stat_path = out_dir / f"attention_condition_stats_{args.split}{args.tag}.csv"
    if stat_path.exists():
        srows = read_csv(stat_path)
        by_cond = collections.defaultdict(list)
        for r in srows:
            by_cond[r["condition"]].append(r)
        att_stats = {}
        for c, rs in by_cond.items():
            def num(k):
                v = [float(r[k]) for r in rs if r.get(k) not in (None, "", "None")]
                return float(np.mean(v)) if v else None
            att_stats[c] = {
                "n": len(rs), "entropy_all": num("entropy_all"),
                "entropy_all_after": num("entropy_all_after"),
                "entropy_target": num("entropy_target"),
                "entropy_anchor": num("entropy_anchor"),
                "entropy_relation": num("entropy_relation"),
                "eff_tokens_all": num("eff_tokens_all"),
                "kl_mean": num("kl_mean"), "kl_max": num("kl_max"),
                "sink_mass_top1pct": num("sink_mass_top1pct"),
            }

    summary = {
        "split": args.split,
        "n_samples": len(manifest),
        "conditions": COND_ORDER,
        "main_table": table,
        "paired": comparisons,
        "attention_stats": att_stats,
        "coverage": {
            c: {"n": len(per_cond[c]),
                "n_applied": int(sum(1 for p in per_cond[c].values()
                                     if str(p.get("applied")) == "True"))}
            for c in per_cond
        },
    }
    write_json(out_dir / f"summary_{args.split}{args.tag}.json", summary)
    print(json.dumps(table, indent=1))
    print("--- key paired comparisons (top1 / iou) ---")
    for c in comparisons:
        if c["metric"] in ("top1_hit", "top1_iou"):
            print(f"{c['comparison']:>16s} {c['metric']:>9s} "
                  f"diff={c['mean_diff']:+.4f} CI=[{c['ci_lo']:+.4f},{c['ci_hi']:+.4f}] "
                  f"sign p={c['sign_p_value']:.4g} perm p={c['perm_p_value']:.4g}")


if __name__ == "__main__":
    main()
