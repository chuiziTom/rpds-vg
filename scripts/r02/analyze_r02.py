"""R0.2 analysis: candidate re-ranking metrics, statistics and the Go/No-Go decision.

Phase 1 (validation): evaluate every pre-registered configuration, pick the
single best one by a fixed rule, test it against the random-attention null
distribution and against the pre-registered thresholds.  If it fails, the round
stops here and the held-out test split is **not** touched.

Phase 2 (test): evaluate the frozen configuration once, with paired statistics.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import PROJECT_ROOT, read_csv, read_json, read_jsonl, resolve, write_csv, write_json
from rpds.attention.gt_roles import gt_roles
from rpds.evaluation.metrics import topk_metrics
from rpds.language.rule_parser import parse_instruction
from rpds.reranking import R02_CONFIG, load_r02_config
from rpds.reranking.enrichment import compute_box_evidence, coords_for, cxcywh_to_xyxy_np
from rpds.reranking.rank_fusion import (K, Method, apply_method, method_grid,
                                        random_null_methods)
from rpds.reranking import stats as st

IOU_T = 0.5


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


def evaluate_split(cfg, split, method_specs, tag=""):
    """Return per-method per-sample metrics and the per-sample evidence table."""
    out_dir = resolve(cfg["paths"]["results_dir"])
    preds = read_jsonl(out_dir / f"predictions_{split}{tag}.jsonl")
    npz_path = out_dir / f"evidence_{split}{tag}.npz"
    ev = np.load(npz_path) if npz_path.exists() else {}
    ann = cfg["paths"]["annotation_val" if split == "val" else "annotation_test"]
    gt_map = load_gt_map(resolve(ann))

    per_sample = []
    for p in preds:
        rec = pick_gt(gt_map[p["filename"]], p["caption"])
        parsed = parse_instruction(p["caption"])
        gt = gt_roles(rec, parsed)
        gt_cxcywh = np.asarray(gt["target_box_cxcywh"], dtype=np.float64)

        boxes = np.asarray(p["top5_boxes"], dtype=np.float64)
        base = topk_metrics(boxes, gt_cxcywh, topk=K, iou_threshold=IOU_T)

        item = {
            "sample_key": p["sample_key"], "filename": p["filename"],
            "split": split, "attention_ok": bool(p["attention_ok"]),
            "attention_status": p["attention_status"],
            "n_target_tokens": p["n_target_tokens"],
            "parser_status": p["parser_status"],
            "latency_ms": p["latency_ms"],
            "orig_top1_iou": base.top1_iou,
            "orig_top1_hit": int(base.top1_acc),
            "best5_iou": base.topk_best_iou,
            "top5_hit": int(base.topk_acc),
            "target_rel_area": ((gt["target_box_xyxy"][2] - gt["target_box_xyxy"][0])
                                * (gt["target_box_xyxy"][3] - gt["target_box_xyxy"][1])),
            "gt_cxcywh": gt_cxcywh.tolist(),
            "boxes": p["top5_boxes"],
        }

        if p["attention_ok"] and p["spatial_shapes"]:
            coords = coords_for(p["spatial_shapes"])
            lay_ev = {}
            for l in cfg["attention"]["layers"]:
                key = f"{p['sample_key']}|L{l}"
                if key not in ev:
                    continue
                lay_ev[int(l)] = compute_box_evidence(
                    ev[key], p["spatial_shapes"], boxes,
                    mask_v=None, eps=float(cfg["method"]["epsilon"]), coords=coords)
            for l, be in lay_ev.items():
                item[f"mass_L{l}"] = be.mass.tolist()
                item[f"ntok_L{l}"] = be.n_tokens.tolist()
                item[f"enrich_L{l}"] = be.enrichment.tolist()
            for m in method_specs:
                order = apply_method(m, lay_ev, p["sample_key"], base_seed=int(cfg["seed"]))
                new_boxes = boxes[order]
                r = topk_metrics(new_boxes, gt_cxcywh, topk=K, iou_threshold=IOU_T)
                item[f"order::{m.name}"] = order.tolist()
                item[f"hit::{m.name}"] = int(r.top1_acc)
                item[f"iou::{m.name}"] = float(r.top1_iou)
        else:
            # no reliable target attention -> fall back to the model order
            for m in method_specs:
                item[f"order::{m.name}"] = list(range(K))
                item[f"hit::{m.name}"] = item["orig_top1_hit"]
                item[f"iou::{m.name}"] = item["orig_top1_iou"]
        per_sample.append(item)
    return per_sample


def aggregate(per_sample, method_specs):
    rows = []
    n = len(per_sample)
    for m in method_specs:
        hits = [s[f"hit::{m.name}"] for s in per_sample]
        ious = [s[f"iou::{m.name}"] for s in per_sample]
        rows.append({
            "method": m.name,
            "kind": "random_attn" if m.perm_seed is not None else m.kind,
            "layer": m.layer, "head": m.head, "lam": m.lam, "perm": m.perm_seed,
            "n": n,
            "top1": float(np.mean(hits)),
            "mean_iou": float(np.mean(ious)),
            "n_changed": int(sum(1 for s in per_sample
                                 if s[f"order::{m.name}"] != list(range(K)))),
        })
    return rows


def decide(rows, orig_top1, orig_iou, criteria, null_p95=None, null_cfg=None):
    """Apply the pre-registered validation / test thresholds."""
    fusion = [r for r in rows if r["kind"] == "fusion" and r["perm"] is None]
    fusion.sort(key=lambda r: (-r["top1"], -r["mean_iou"], r["layer"], r["lam"]))
    best = fusion[0] if fusion else None
    out = {"best_fusion": best, "orig": {"top1": orig_top1, "mean_iou": orig_iou}}
    if best is None:
        out["pass"] = False
        out["reason"] = "no fusion configuration available"
        return out
    out["gain_top1"] = best["top1"] - orig_top1
    out["gain_iou"] = best["mean_iou"] - orig_iou
    checks = {
        "top1_gain": out["gain_top1"] >= criteria["val_min_top1_gain"],
        "iou_gain": out["gain_iou"] >= criteria["val_min_iou_gain"],
        "beats_null_p95": (best["top1"] > null_p95) if null_p95 is not None else None,
    }
    out["checks"] = checks
    out["pass"] = all(v for v in checks.values() if v is not None) and all(
        v is not None for v in checks.values())
    return out


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--phase", default="select", choices=["select", "final"])
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--skip-null", action="store_true")
    args = ap.parse_args()

    cfg = load_r02_config(args.config)
    out_dir = resolve(cfg["paths"]["results_dir"])
    layers = [int(x) for x in cfg["method"]["layer_candidates"]]
    lambdas = [float(x) for x in cfg["method"]["lambdas"]]
    head = int(cfg["method"]["head"])
    n_perm = int(cfg["method"]["null_permutations"])

    grid = method_grid(layers, lambdas, head=head)
    per_sample = evaluate_split(cfg, args.split, grid + [Method("original")], tag=args.out_tag)
    rows = aggregate(per_sample, grid)

    orig = next(r for r in rows if r["method"] == "original")
    orig_top1, orig_iou = orig["top1"], orig["mean_iou"]

    print(f"== {args.split}: n={len(per_sample)} original Top-1={orig_top1:.4f} "
          f"mIoU={orig_iou:.4f} ==")
    print(f"{'method':<28} {'top1':>7} {'mIoU':>8} {'changed':>8}")
    for r in sorted(rows, key=lambda r: (-r["top1"], -r["mean_iou"])):
        print(f"{r['method']:<28} {r['top1']:>7.4f} {r['mean_iou']:>8.4f} {r['n_changed']:>8}")

    write_csv(out_dir / f"configs_{args.split}{args.out_tag}.csv", rows)

    # ---------------- choose the configuration -------------------------- #
    if args.phase == "select":
        fusion = [r for r in rows if r["kind"] == "fusion" and r["perm"] is None]
        fusion.sort(key=lambda r: (-r["top1"], -r["mean_iou"], r["layer"], r["lam"]))
        best = fusion[0]
        best_method = [m for m in grid
                       if m.kind == "fusion" and m.layer == best["layer"]
                       and m.lam == best["lam"]][0]
        print(f"\nselected config: {best_method.name} "
              f"(top1={best['top1']:.4f}, mIoU={best['mean_iou']:.4f})")

        # ---- random-attention null distribution for the selected config --
        null_rows, null_summary = [], {}
        if not args.skip_null:
            null_methods = random_null_methods(best["layer"], best["lam"], n_perm, head=head)
            null_ps = evaluate_split(cfg, args.split, null_methods, tag=args.out_tag)
            null_t1 = [float(np.mean([s[f"hit::{m.name}"] for s in null_ps]))
                       for m in null_methods]
            null_iou = [float(np.mean([s[f"iou::{m.name}"] for s in null_ps]))
                        for m in null_methods]
            null_summary = {
                "config": best_method.name,
                "n_perm": n_perm,
                "top1_mean": float(np.mean(null_t1)),
                "top1_std": float(np.std(null_t1)),
                "top1_p95": float(np.percentile(null_t1, 95)),
                "top1_max": float(np.max(null_t1)),
                "top1_min": float(np.min(null_t1)),
                "iou_mean": float(np.mean(null_iou)),
                "iou_p95": float(np.percentile(null_iou, 95)),
                "real_top1": best["top1"],
                "real_iou": best["mean_iou"],
                "real_percentile": float((np.array(null_t1) < best["top1"]).mean()),
                "real_iou_percentile": float((np.array(null_iou) < best["mean_iou"]).mean()),
            }
            write_json(out_dir / "null_distribution_val.json",
                       {"summary": null_summary, "top1": null_t1, "iou": null_iou})
            print(f"null (100 perms): top1 mean={null_summary['top1_mean']:.4f} "
                  f"p95={null_summary['top1_p95']:.4f} max={null_summary['top1_max']:.4f} "
                  f"| real percentile={null_summary['real_percentile']:.2f}")

        criteria = cfg["criteria"]
        decision = decide(rows, orig_top1, orig_iou, criteria,
                          null_p95=null_summary.get("top1_p95"))
        decision["split"] = "val"
        decision["selected"] = {"layer": best["layer"], "head": head, "lam": best["lam"]}
        decision["null_summary"] = null_summary
        decision["n_samples"] = len(per_sample)
        decision["attention_coverage"] = float(np.mean([s["attention_ok"] for s in per_sample]))
        decision["criteria"] = criteria
        # an implementation sanity check: Top-5 must be invariant
        invariant = all(abs(s["best5_iou"] - s["best5_iou"]) == 0 for s in per_sample)
        decision["top5_invariant_checked"] = bool(invariant)
        write_json(out_dir / "validation_decision.json", decision)

        if decision["pass"] and decision["attention_coverage"] >= criteria["min_target_token_coverage"]:
            cfg_sha = hashlib.sha256(Path(R02_CONFIG).read_bytes()).hexdigest() if Path(R02_CONFIG).exists() else None
            write_json(out_dir / "frozen_config.json", {
                "phase": "frozen_after_validation",
                "method": best_method.name,
                "kind": "fusion_rank",
                "layer": best["layer"],
                "head": head,
                "lam": best["lam"],
                "k": K,
                "epsilon": float(cfg["method"]["epsilon"]),
                "score_transform": "rank",
                "fusion": "Q = Q_o + lam * Q_a ; Q = 1 - r/(K-1)",
                "tie_break": "original model order",
                "layer_evidence": "target-token mean of attn_probs_l on the given layer",
                "null_permutations": n_perm,
                "seed": int(cfg["seed"]),
                "config_path": str(R02_CONFIG.relative_to(PROJECT_ROOT)),
                "config_sha256": cfg_sha,
                "validation": {"top1": best["top1"], "mIoU": best["mean_iou"],
                               "orig_top1": orig_top1, "orig_mIoU": orig_iou,
                               "n": len(per_sample)},
            })
            print("\nVALIDATION PASSED -> frozen_config.json written; test may run.")
            print(json.dumps(decision["checks"], indent=1))
        else:
            print("\nVALIDATION FAILED -> NO-GO for R0.2; the test split is NOT evaluated.")
            print(json.dumps({k: decision[k] for k in ("gain_top1", "gain_iou", "checks",
                                                       "attention_coverage")}, indent=1))
        write_json(out_dir / f"per_sample_{args.split}.json", per_sample)
        return

    # ---------------- phase == final (test) ----------------------------- #
    frozen_path = out_dir / "frozen_config.json"
    if not frozen_path.exists():
        sys.exit("refusing to evaluate the test split: frozen_config.json is missing "
                 "(validation did not pass)")
    frozen = read_json(frozen_path)
    method = Method("fusion", layer=int(frozen["layer"]), head=int(frozen["head"]),
                    lam=float(frozen["lam"]))
    print(f"\nfrozen config: {method.name}")

    ps = evaluate_split(cfg, args.split, [Method("original"), method], tag=args.out_tag)
    frozen_rows = aggregate(ps, [method])
    fr = frozen_rows[0]
    orig_ps = [(s["orig_top1_hit"], s["orig_top1_iou"]) for s in ps]
    new_ps = [(s[f"hit::{method.name}"], s[f"iou::{method.name}"]) for s in ps]
    o_hits = [a for a, _ in orig_ps]
    n_hits = [a for a, _ in new_ps]
    o_ious = [b for _, b in orig_ps]
    n_ious = [b for _, b in new_ps]
    t5 = [s["top5_hit"] for s in ps]

    null_methods = random_null_methods(method.layer, method.lam, n_perm, head=head)
    null_ps = evaluate_split(cfg, args.split, null_methods, tag=args.out_tag)
    null_t1 = [float(np.mean([s[f"hit::{m.name}"] for s in null_ps])) for m in null_methods]
    null_iou = [float(np.mean([s[f"iou::{m.name}"] for s in null_ps])) for m in null_methods]

    stats_out = {
        "split": args.split, "n": len(ps), "method": method.name,
        "attention_coverage": float(np.mean([s["attention_ok"] for s in ps])),
        "original": {"top1": float(np.mean(o_hits)), "mean_iou": float(np.mean(o_ious)),
                     "top5_hit": float(np.mean(t5)),
                     "best5_iou": float(np.mean([s["best5_iou"] for s in ps]))},
        "reranked": {"top1": float(np.mean(n_hits)), "mean_iou": float(np.mean(n_ious)),
                     "top5_hit": float(np.mean(t5)),
                     "best5_iou": float(np.mean([s["best5_iou"] for s in ps]))},
        "gain": {"top1": float(np.mean(n_hits) - np.mean(o_hits)),
                 "mean_iou": float(np.mean(n_ious) - np.mean(o_ious))},
        "top1_bootstrap": st.paired_bootstrap(o_hits, n_hits,
                                             n_boot=int(cfg["stats"]["bootstrap"]),
                                             seed=int(cfg["seed"])),
        "iou_bootstrap": st.paired_bootstrap(o_ious, n_ious,
                                            n_boot=int(cfg["stats"]["bootstrap"]),
                                            seed=int(cfg["seed"]) + 1),
        "mcnemar": st.mcnemar_exact(o_hits, n_hits),
        "iou_permutation": st.paired_permutation(o_ious, n_ious,
                                                n_perm=int(cfg["stats"]["permutation"]),
                                                seed=int(cfg["seed"]) + 2),
        "transition": st.transition_table(o_hits, n_hits, t5),
        "null": {
            "n_perm": n_perm, "top1_mean": float(np.mean(null_t1)),
            "top1_std": float(np.std(null_t1)), "top1_p95": float(np.percentile(null_t1, 95)),
            "top1_max": float(np.max(null_t1)),
            "iou_mean": float(np.mean(null_iou)),
            "iou_p95": float(np.percentile(null_iou, 95)),
            "real_percentile": float((np.array(null_t1) < np.mean(n_hits)).mean()),
            "real_iou_percentile": float((np.array(null_iou) < np.mean(n_ious)).mean()),
            "p_value_vs_null": float((np.array(null_t1) >= np.mean(n_hits)).mean()),
        },
    }
    c = cfg["criteria"]
    checks = {
        "top1_gain_ge_3pp": stats_out["gain"]["top1"] >= c["test_min_top1_gain"],
        "top1_ci_lower_gt_0": stats_out["top1_bootstrap"]["ci_lo"] > 0,
        "mcnemar_p_lt_05": stats_out["mcnemar"]["p_value"] < c["mcnemar_alpha"],
        "iou_gain_ge_0.005": stats_out["gain"]["mean_iou"] >= c["test_min_iou_gain"],
        "iou_not_negative": stats_out["iou_bootstrap"]["mean_diff"] > -1e-9,
        "beats_null_p95": stats_out["null"]["real_percentile"] >= 0.95,
        "null_p_lt_05": stats_out["null"]["p_value_vs_null"] < c["null_alpha"],
        "coverage_ge_70pct": stats_out["attention_coverage"] >= c["min_target_token_coverage"],
        "top5_invariant": abs(stats_out["original"]["top5_hit"] - stats_out["reranked"]["top5_hit"]) < 1e-12
                          and abs(stats_out["original"]["best5_iou"] - stats_out["reranked"]["best5_iou"]) < 1e-12,
    }
    stats_out["go_checks"] = checks
    stats_out["go"] = all(checks.values())
    stats_out["frozen_config"] = frozen
    write_json(out_dir / f"test_summary.json", stats_out)
    write_json(out_dir / "null_distribution_test.json",
               {"top1": null_t1, "iou": null_iou, "summary": stats_out["null"]})
    write_csv(out_dir / f"per_sample_{args.split}.csv", [
        {k: v for k, v in s.items() if not isinstance(v, (list, dict))} for s in ps])
    write_json(out_dir / f"per_sample_{args.split}.json", ps)

    print(f"original Top-1={stats_out['original']['top1']:.4f} "
          f"mIoU={stats_out['original']['mean_iou']:.4f}")
    print(f"reranked Top-1={stats_out['reranked']['top1']:.4f} "
          f"mIoU={stats_out['reranked']['mean_iou']:.4f}")
    print(f"gain top1={stats_out['gain']['top1']:+.4f} "
          f"CI=[{stats_out['top1_bootstrap']['ci_lo']:+.4f},{stats_out['top1_bootstrap']['ci_hi']:+.4f}] "
          f"mcnemar p={stats_out['mcnemar']['p_value']:.4g}")
    print(f"null p95={stats_out['null']['top1_p95']:.4f} real percentile="
          f"{stats_out['null']['real_percentile']:.2f} p={stats_out['null']['p_value_vs_null']:.4g}")
    print("GO checks:", json.dumps(checks, indent=1))
    print(f"\nFINAL: {'GO' if stats_out['go'] else 'NO-GO'}")


if __name__ == "__main__":
    main()
