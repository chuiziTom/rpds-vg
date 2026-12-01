"""Build the R0.1 image-disjoint validation / held-out-test manifests.

Rules implemented (task book section 10.2)
-----------------------------------------
* one instruction per image;
* the test pool contains only images that never appear in the val image pool;
* images used by the previous RPDS-VG round are excluded:
    - ``results/debug_manifest.csv`` (20 val debug queries)  -> excluded from val
    - ``results/eval_manifest.csv``  (150 test queries)      -> excluded from test
* the *union* of both old image sets is excluded from **both** new splits, which
  is stricter than required and removes any leakage between rounds;
* deterministic seed 20261201;
* stratified over directional-single-anchor / attribute-only / small-target /
  multi-anchor.

The written manifests contain **no ground truth** (no boxes, no ids).  GT is
used here only to stratify the sample set and to report split statistics.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import PROJECT_ROOT, load_config, read_jsonl, resolve, write_json  # noqa
from rpds.language.rule_parser import parse_instruction  # noqa
from rpds.attention.token_roles import SUPPORTED_RELATIONS  # noqa

# Strata follow the task book: single-anchor directional relations, attribute-only
# (no reference object at all), multi-anchor, plus an explicit bucket for
# single-anchor instructions whose relation is not one of left/right/above/below
# (top-left, front, ...) so that they are neither dropped nor silently treated
# as supported.  "small-target" is not a sampling stratum: it is computed from
# the GT target area at analysis time (GT never enters the inference manifest).
STRATA = ("directional_single_anchor", "other_relation", "multi_anchor", "attribute_only")
QUOTA = {
    "directional_single_anchor": 100,
    "other_relation": 45,
    "multi_anchor": 30,
    "attribute_only": 25,
}


def rel_area(box, w, h):
    x1, y1, x2, y2 = box
    return abs((x2 - x1) * (y2 - y1)) / (w * h)


def classify(rec: dict, small_thr: float):
    caption = rec["grounding"]["caption"]
    parsed = parse_instruction(caption)
    rel = (parsed.anchors[0].target_relative_to_anchor if len(parsed.anchors) == 1 else None)
    supported = (len(parsed.anchors) == 1 and rel in SUPPORTED_RELATIONS
                 and parsed.parse_status == "ok")
    if supported:
        return "directional_single_anchor", parsed
    if len(parsed.anchors) > 1:
        return "multi_anchor", parsed
    if not parsed.anchors:
        return "attribute_only", parsed
    return "other_relation", parsed


def old_images(path: Path):
    if not path.exists():
        return set()
    out = set()
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = row.get("image_path") or ""
            if p:
                out.add(os.path.basename(p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--n-test", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = args.seed or cfg["seed"]
    n_val = args.n_val or cfg["splits"]["n_val"]
    n_test = args.n_test or cfg["splits"]["n_test"]
    out_dir = resolve(cfg["paths"]["results_dir"])

    old_eval = old_images(PROJECT_ROOT / "results" / "eval_manifest.csv")
    old_debug = old_images(PROJECT_ROOT / "results" / "debug_manifest.csv")
    old_all = old_eval | old_debug
    print(f"prior-round images: eval={len(old_eval)} debug={len(old_debug)} union={len(old_all)}")

    val_rows = read_jsonl(resolve(cfg["paths"]["annotation_val"]))
    test_rows = read_jsonl(resolve(cfg["paths"]["annotation_test"]))

    def group(rows):
        g = collections.defaultdict(list)
        for r in rows:
            g[r["filename"]].append(r)
        return g

    val_g, test_g = group(val_rows), group(test_rows)
    val_imgs, test_imgs = set(val_g), set(test_g)
    overlap = val_imgs & test_imgs
    print(f"val images={len(val_imgs)} test images={len(test_imgs)} overlap={len(overlap)}")
    test_pool_imgs = test_imgs - val_imgs - old_all

    areas = [rel_area(r["grounding"]["regions"][0]["bbox"], r["width"], r["height"])
             for r in val_rows + test_rows]
    small_thr = float(np.percentile(areas, 20))
    print(f"small-target threshold (rel area <= {small_thr:.5f})")

    def pick_one_per_image(imgs, g):
        out = {}
        n_empty = 0
        order = {"directional_single_anchor": 0, "other_relation": 1,
                 "multi_anchor": 2, "attribute_only": 3}
        for img in sorted(imgs):
            best, best_rank = None, 99
            for r in g[img]:
                if not str(r["grounding"].get("caption", "")).strip():
                    n_empty += 1
                    continue  # upstream defect: empty caption cannot be tokenised
                stratum, parsed = classify(r, small_thr)
                if order[stratum] < best_rank:
                    best, best_rank = (r, stratum, parsed), order[stratum]
            if best is not None:
                out[img] = best
        if n_empty:
            print(f"  skipped {n_empty} records with an empty caption")
        return out

    def sample_split(candidates, n, split_name, rng, excluded):
        by_stratum = collections.defaultdict(list)
        for img, (rec, stratum, parsed) in candidates.items():
            if img in excluded:
                continue
            by_stratum[stratum].append((img, rec, parsed))
        for k in by_stratum:
            by_stratum[k].sort(key=lambda t: t[0])
            rng.shuffle(by_stratum[k])
        chosen, used = [], set()
        for stratum in STRATA:
            q = min(QUOTA[stratum], len(by_stratum[stratum]), n - len(chosen))
            for item in by_stratum[stratum][:q]:
                chosen.append((stratum,) + item)
                used.add(item[0])
        if len(chosen) < n:
            rest = []
            for stratum in STRATA:
                rest += [(stratum,) + it for it in by_stratum[stratum] if it[0] not in used]
            rest.sort(key=lambda t: (STRATA.index(t[0]), t[1]))
            rng.shuffle(rest)
            chosen += rest[: n - len(chosen)]
        chosen = chosen[:n]
        chosen.sort(key=lambda t: t[1])
        print(f"{split_name}: {len(chosen)} samples "
              f"(pool {len(candidates)} images, {len(excluded)} excluded)")
        return chosen

    rng = random.Random(seed)
    val_cand = pick_one_per_image(val_imgs, val_g)
    test_cand = pick_one_per_image(test_pool_imgs, test_g)
    val_sel = sample_split(val_cand, n_val, "val", rng, old_all)
    test_sel = sample_split(test_cand, n_test, "test", rng, old_all)

    manifest_root = out_dir / "manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)

    stats = {}
    for split, sel in (("val", val_sel), ("test", test_sel)):
        rows, gt_stats = [], []
        for stratum, img, rec, parsed in sel:
            rel = (parsed.anchors[0].target_relative_to_anchor
                   if len(parsed.anchors) == 1 else None)
            rows.append({
                "sample_key": f"{split}:{img}",
                "split": split,
                "filename": img,
                "caption": rec["grounding"]["caption"],
                "stratum": stratum,
                "parse_status": parsed.parse_status,
                "parsed_relation": rel,
                "n_parsed_anchors": len(parsed.anchors),
                "image_width": rec["width"],
                "image_height": rec["height"],
            })
            gt_stats.append({"n_regions": len(rec["grounding"]["regions"]),
                             "target_rel_area": rel_area(rec["grounding"]["regions"][0]["bbox"],
                                                         rec["width"], rec["height"])})
        mpath = manifest_root / f"{split}.jsonl"
        with open(mpath, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        stats[split] = {
            "n": len(rows),
            "manifest": str(mpath.relative_to(PROJECT_ROOT)),
            "strata": dict(collections.Counter(r["stratum"] for r in rows)),
            "parse_status": dict(collections.Counter(r["parse_status"] for r in rows)),
            "parsed_relation": {str(k): v for k, v in
                                collections.Counter(r["parsed_relation"] for r in rows).items()},
            "n_images": len({r["filename"] for r in rows}),
            "n_unique_captions": len({r["caption"] for r in rows}),
            "median_target_rel_area": float(np.median([g["target_rel_area"] for g in gt_stats])),
            "mean_gt_regions": float(np.mean([g["n_regions"] for g in gt_stats])),
            "n_overlapping_prior_round": len({r["filename"] for r in rows} & old_all),
        }

    summary = {
        "seed": seed,
        "official_val_images": len(val_imgs),
        "official_test_images": len(test_imgs),
        "official_val_test_image_overlap": len(overlap),
        "test_only_images_available": len(test_pool_imgs),
        "small_target_threshold_rel_area": small_thr,
        "quota": QUOTA,
        "splits": stats,
        "prior_round_exclusion": {
            "debug_manifest_images": len(old_debug),
            "eval_manifest_images": len(old_eval),
            "union_excluded_from_both_splits": len(old_all),
            "val_samples_overlapping_prior": stats["val"]["n_overlapping_prior_round"],
            "test_samples_overlapping_prior": stats["test"]["n_overlapping_prior_round"],
        },
        "val_test_image_overlap_in_manifest": len({r[1] for r in val_sel} & {r[1] for r in test_sel}),
    }
    write_json(out_dir / "split_summary.json", summary)
    print(json.dumps(summary["splits"], indent=1)[:1800])
    print("prior-round overlap in new splits:",
          summary["prior_round_exclusion"]["val_samples_overlapping_prior"],
          summary["prior_round_exclusion"]["test_samples_overlapping_prior"])


if __name__ == "__main__":
    main()
