"""Extract role-level attention heatmaps for the qualitative figures.

For a handful of samples (selected from the paired A/E outcomes) this script
runs the model under conditions A, D, E and F and stores the head-averaged
attention of the Target / Anchor / Relation tokens on the finest encoder level.

Ground truth is used ONLY to draw boxes later; it never enters the model.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import (load_config, normalise_caption, read_csv, read_jsonl, resolve,
                         write_json)
from rpds.attention.capture import AttentionInstrumentation
from rpds.attention import spatial_prior as sp
from rpds.attention.reallocation import make_reallocator
from rpds.attention.gt_roles import gt_roles
from rpds.language.rule_parser import parse_instruction
from rpds.attention.token_roles import Role, encode_with_roles

CONDS = ("A", "D", "E", "F")
ROLES = (Role.TARGET, Role.ANCHOR, Role.RELATION)


def select_cases(csv_path, n_each=5):
    rows = read_csv(csv_path)
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["sample_key"]][r["condition"]] = r
    groups = {"E_fix_A_fail": [], "A_fix_E_fail": [], "both_success": [], "both_fail": []}
    for k, d in by.items():
        if "A" not in d or "E" not in d:
            continue
        a, e = int(d["A"]["top1_hit"]), int(d["E"]["top1_hit"])
        if a == 0 and e == 1:
            groups["E_fix_A_fail"].append(k)
        elif a == 1 and e == 0:
            groups["A_fix_E_fail"].append(k)
        elif a == 1 and e == 1:
            groups["both_success"].append(k)
        else:
            groups["both_fail"].append(k)
    out = []
    for g, ks in groups.items():
        for k in sorted(ks)[:n_each]:
            out.append((g, k))
    return out, groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-each", type=int, default=5)
    ap.add_argument("--out", default="results/r01_attention/attention_maps.npz")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = resolve(cfg["paths"]["results_dir"])
    cases, groups = select_cases(out_dir / f"per_sample_metrics_{args.split}.csv", args.n_each)
    print({k: len(v) for k, v in groups.items()}, "selected", len(cases))

    manifest = {r["sample_key"]: r for r in
                read_jsonl(out_dir / "manifests" / f"{args.split}.jsonl")}
    gt_map = collections.defaultdict(list)
    ann = resolve(cfg["paths"]["annotation_val" if args.split == "val" else "annotation_test"])
    for r in read_jsonl(ann):
        gt_map[r["filename"]].append(r)

    from rpds.model_runner import AerialVGRunner

    runner = AerialVGRunner(cfg)
    image_dir = resolve(cfg["paths"]["image_dir"])

    store = {}
    meta = []
    for group, key in cases:
        m = manifest[key]
        rec = [r for r in gt_map[m["filename"]] if r["grounding"]["caption"] == m["caption"]][0]
        caption = normalise_caption(m["caption"])
        parsed = parse_instruction(caption)
        roles = encode_with_roles(runner.tokenizer, parsed)
        gt = gt_roles(rec, parsed)
        image_path = os.path.join(image_dir, m["filename"])

        for cond in CONDS:
            maps = {}
            _captured_shapes = []

            def cb(probs, probe, _cond=cond, _maps=maps, _shapes=_captured_shapes):
                realloc = make_reallocator(_cond, cfg, roles, roles.relation, key)
                new = realloc(probs, probe)
                p = (new if new is not None else probs)
                valid = torch.ones(p.shape[-1], dtype=torch.bool, device=p.device)
                if not _shapes:
                    _shapes.append([int(v) for v in probe.spatial_shapes[0].tolist()])
                with torch.no_grad():
                    agg = {}
                    for role in ROLES:
                        idx = roles.indices(role)
                        if not idx:
                            continue
                        per_head = [sp.role_prior(p[h], idx, valid) for h in range(p.shape[0])]
                        per_head = [x for x in per_head if x is not None]
                        if per_head:
                            agg[role.value] = torch.stack(per_head).mean(0)
                    agg["All"] = p.mean(dim=(0, 1))
                _maps.update({k: v.detach().float().cpu().numpy() for k, v in agg.items()})
                return new

            inst = AttentionInstrumentation(runner.model, cb)
            runner.infer(image_path, caption, instrumentation=inst)
            shapes0 = _captured_shapes[0] if _captured_shapes else (1, 1)
            # keep only the finest level and reshape it to a 2D grid
            h0, w0 = shapes0
            for role_name, arr in maps.items():
                store[f"{key}|{cond}|{role_name}"] = arr[: h0 * w0].reshape(h0, w0)
        meta.append({
            "sample_key": key, "group": group, "filename": m["filename"],
            "caption": m["caption"], "stratum": m["stratum"],
            "parsed_relation": roles.relation,
            "gt_target_box": gt["target_box_xyxy"],
            "gt_anchor_box": gt.get("anchor_box_xyxy"),
            "gt_all_boxes": gt["all_boxes_xyxy"],
            "parsed_target": parsed.target.phrase if parsed.target else "",
            "parsed_anchor": parsed.anchors[0].phrase if parsed.anchors else "",
        })
        print(f"[maps] {group} {key}")

    np.savez_compressed(resolve(args.out), **{k: v for k, v in store.items()})
    with open(resolve(args.out).with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"[maps] wrote {len(store)} maps for {len(meta)} samples")


if __name__ == "__main__":
    main()
