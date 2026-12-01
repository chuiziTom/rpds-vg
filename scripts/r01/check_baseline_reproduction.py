"""Integrity check: does this round reproduce the previous round's AerialVG baseline?

The previous round (v0.3.0) dumped top-5 boxes for the *full* 4723-sample official
test split in ``results/full_test_baseline.json`` after validating it against the
paper (Top-1 50.67 / Top-5 87.95).  For the subset of images/instructions that
appear in both, we compare the rank-0 box of the current condition A against the
stored one.

A large disagreement would mean this round's inference pipeline (preprocessing,
padding, MSDeformAttn fallback) is not equivalent to the validated one.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import PROJECT_ROOT, load_config, read_jsonl, resolve, write_json


def main(split="test"):
    cfg = load_config()
    out_dir = resolve(cfg["paths"]["results_dir"])
    prior = json.load(open(PROJECT_ROOT / "results" / "full_test_baseline.json"))
    prior_map = {}
    for rec in prior["predictions"]:
        p = rec.get("prediction")
        if isinstance(p, dict):
            key = (Path(rec["image_path"]).name, p.get("instruction_used") or rec["instruction"])
            prior_map[key] = p

    rows = read_jsonl(out_dir / f"predictions_{split}.jsonl")
    mine = [r for r in rows if r["condition"] == "A"]
    manifest = {r["sample_key"]: r for r in
                read_jsonl(out_dir / "manifests" / f"{split}.jsonl")}

    matched, diffs = 0, []
    for r in mine:
        m = manifest[r["sample_key"]]
        cap = m["caption"].strip()
        key = (m["filename"], cap)
        if key not in prior_map:
            key = (m["filename"], cap + "." if not cap.endswith((".", "?", "!")) else cap)
        p = prior_map.get(key)
        if p is None:
            continue
        matched += 1
        a = json.loads(r["top5_boxes"])[0]
        b = p["boxes_cxcywh_norm"][0]
        diffs.append(max(abs(x - y) for x, y in zip(a, b)))

    summary = {
        "split": split,
        "n_condition_A": len(mine),
        "n_matched_in_prior_dump": matched,
        "max_abs_top1_box_diff": max(diffs) if diffs else None,
        "median_abs_top1_box_diff": statistics.median(diffs) if diffs else None,
        "frac_with_diff_lt_1e-3": (sum(d < 1e-3 for d in diffs) / len(diffs)) if diffs else None,
        "frac_with_diff_lt_1e-2": (sum(d < 1e-2 for d in diffs) / len(diffs)) if diffs else None,
        "prior_round_reported": {"top1_full_test": 0.5067, "top5_full_test": 0.8795,
                                 "source": "results/summary.json / README v0.2.0"},
    }
    write_json(out_dir / f"baseline_reproduction_{split}.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
