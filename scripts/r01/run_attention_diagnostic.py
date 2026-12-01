"""Phase 1: attention diagnostic on the original (unmodified) model.

This is an **analysis** process: it reads ground truth to reduce the attention
maps into role-level statistics.  It never changes attention, and its
predictions are not used for any reported metric — they are only compared for
equality against the GT-free dump produced by ``run_attention_reallocation.py``
(integrity check).

Outputs
-------
attention_diagnostics{tag}.csv      one row per sample/layer/head/role
attention_diagnostic_meta{tag}.csv  token-role bookkeeping per sample
diagnostics_summary{tag}.json       aggregated tables
parse_quality{tag}.json             text-parser vs annotation agreement
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import (load_config, normalise_caption, read_jsonl, resolve, set_seed,
                         write_csv, write_json)
from rpds.attention.capture import AttentionInstrumentation
from rpds.attention.metrics import DiagnosticProbe, summarise
from rpds.attention.gt_roles import gt_roles
from rpds.attention.token_roles import Role, encode_with_roles
from rpds.attention.reallocation import make_reallocator
from rpds.evaluation.selection import select_topk
from rpds.language.rule_parser import parse_instruction


def load_gt(annotation_path: Path) -> dict:
    out = collections.defaultdict(list)
    for r in read_jsonl(annotation_path):
        out[r["filename"]].append(r)
    return out


def pick_gt_record(gt_rows, caption):
    for r in gt_rows:
        if r["grounding"]["caption"] == caption:
            return r
    return gt_rows[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--layers", default="0,1,2,3,4,5")
    ap.add_argument("--conditions", default="A",
                    help="A = pure diagnostic; A,E,F also measure post-intervention mass")
    ap.add_argument("--out-tag", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    conds = [c.strip().upper() for c in args.conditions.split(",") if c.strip()]

    out_dir = resolve(cfg["paths"]["results_dir"])
    manifest = read_jsonl(out_dir / "manifests" / f"{args.split}.jsonl")
    if args.limit:
        manifest = manifest[: args.limit]
    image_dir = resolve(cfg["paths"]["image_dir"])
    ann = cfg["paths"]["annotation_val" if args.split == "val" else "annotation_test"]
    gt_map = load_gt(resolve(ann))

    from rpds.model_runner import AerialVGRunner

    runner = AerialVGRunner(cfg)

    diag_rows, meta_rows, pred_rows = [], [], []
    t0 = time.time()
    for i, rec in enumerate(manifest):
        image_path = os.path.join(image_dir, rec["filename"])
        caption = normalise_caption(rec["caption"])
        parsed = parse_instruction(caption)
        roles = encode_with_roles(runner.tokenizer, parsed,
                                  max_text_len=int(cfg["runtime"]["max_text_len"]))
        gt_rec = pick_gt_record(gt_map[rec["filename"]], rec["caption"])
        gt = gt_roles(gt_rec, parsed)

        meta_rows.append({
            "sample_key": rec["sample_key"], "split": args.split,
            "stratum": rec["stratum"], "parse_status": parsed.parse_status,
            "parsed_relation": roles.relation,
            "parsed_target": (parsed.target.phrase if parsed.target else ""),
            "parsed_anchor": (parsed.anchors[0].phrase if parsed.anchors else ""),
            "n_parsed_anchors": len(parsed.anchors),
            "n_tok_target": len(roles.indices(Role.TARGET)),
            "n_tok_anchor": len(roles.indices(Role.ANCHOR)),
            "n_tok_relation": len(roles.indices(Role.RELATION)),
            "n_tok_context": len(roles.indices(Role.CONTEXT)),
            "n_tok_other": len(roles.indices(Role.OTHER)),
            "tokenizer_status": roles.status,
            "relation_applicable": int(roles.relation_applicable),
            "gt_target_phrase": gt_rec["grounding"]["regions"][0].get("phrase", ""),
            "gt_anchor_phrase": gt.get("anchor_phrase_gt") or "",
            "gt_anchor_match_score": gt["anchor_match_similarity"],
            "gt_relation_raw": (gt_rec["grounding"]["regions"][1].get("realation")
                                if len(gt_rec["grounding"]["regions"]) > 1 else ""),
            "gt_relation_normalised": gt["anchor_relation_gt"],
            "gt_relation_target_frame": gt["relation_target_frame"],
            "gt_n_regions": gt["n_regions"],
            "gt_target_rel_area": ((gt["target_box_xyxy"][2] - gt["target_box_xyxy"][0])
                                   * (gt["target_box_xyxy"][3] - gt["target_box_xyxy"][1])),
            "caption": rec["caption"],
        })

        for cond in conds:
            probe = DiagnosticProbe(cfg, rec["sample_key"], roles, gt, layers=layers)
            realloc = None if cond == "A" else make_reallocator(
                cond, cfg, roles, roles.relation, rec["sample_key"])

            def cb(probs, p, _probe=probe, _realloc=realloc):
                out = _realloc(probs, p) if _realloc is not None else None
                _probe(out if out is not None else probs, p)
                return out

            inst = AttentionInstrumentation(runner.model, cb)
            out = runner.infer(image_path, caption, instrumentation=inst)
            _, top5 = select_topk(out["scores"], out["boxes"], 5)
            pred_rows.append({
                "sample_key": rec["sample_key"], "condition": cond,
                "top5_boxes": json.dumps([[round(v, 6) for v in b] for b in top5.tolist()]),
            })
            for r in probe.stats.rows:
                diag_rows.append({**r, "split": args.split, "condition": cond,
                                  "stratum": rec["stratum"],
                                  "parse_status": parsed.parse_status})
        if (i + 1) % 10 == 0:
            print(f"[diag] {i+1}/{len(manifest)} ({time.time()-t0:.0f}s)", flush=True)

    tag = args.out_tag
    write_csv(out_dir / f"attention_diagnostics{tag}.csv", diag_rows)
    write_csv(out_dir / f"attention_diagnostic_meta{tag}.csv", meta_rows)
    with open(out_dir / f"diagnostic_predictions{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in pred_rows:
            f.write(json.dumps(r) + "\n")

    summary = {
        "split": args.split, "n_samples": len(manifest), "conditions": conds,
        "layers": layers, "seconds": time.time() - t0,
        "by_role_layer": summarise(diag_rows, by=("condition", "stratum", "role", "layer")),
        "by_role_head": summarise(diag_rows, by=("condition", "role", "head")),
        "by_role_layer_head": summarise(diag_rows, by=("condition", "role", "layer", "head")),
        "by_stratum_role_layer": summarise(diag_rows, by=("stratum", "role", "layer")),
    }
    write_json(out_dir / f"diagnostics_summary{tag}.json", summary)

    n = len(meta_rows)
    tgt_ok, anchor_ok = 0, 0
    for m in meta_rows:
        a = (m["parsed_target"] or "").lower().strip()
        b = (m["gt_target_phrase"] or "").lower().strip()
        if a and b and (a in b or b in a):
            tgt_ok += 1
        if m["gt_anchor_match_score"] >= 0.5:
            anchor_ok += 1
    diagnostics = {
        "n": n,
        "parse_status_ok_frac": sum(1 for m in meta_rows if m["parse_status"] == "ok") / max(1, n),
        "relation_applicable_frac": sum(m["relation_applicable"] for m in meta_rows) / max(1, n),
        "target_phrase_matches_gt_region0": tgt_ok,
        "target_match_frac": tgt_ok / max(1, n),
        "anchor_phrase_matches_a_gt_region": anchor_ok,
        "anchor_match_frac": anchor_ok / max(1, n),
        "tokenizer_status": dict(collections.Counter(m["tokenizer_status"] for m in meta_rows)),
        "relation_target_frame": dict(collections.Counter(m["gt_relation_target_frame"]
                                                          for m in meta_rows)),
        "mean_tok_target": sum(m["n_tok_target"] for m in meta_rows) / max(1, n),
        "mean_tok_anchor": sum(m["n_tok_anchor"] for m in meta_rows) / max(1, n),
        "mean_tok_relation": sum(m["n_tok_relation"] for m in meta_rows) / max(1, n),
    }
    write_json(out_dir / f"parse_quality{tag}.json", diagnostics)
    print(json.dumps(diagnostics, indent=1))
    print(f"[diag] wrote {len(diag_rows)} diagnostic rows in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
