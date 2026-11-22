#!/usr/bin/env python3
"""Build disjoint debug/evaluation manifests from official AerialVG splits.

Debug samples come from ``vg_val_odvg.jsonl``; evaluation samples come from
``vg_test_odvg.jsonl``. Selection is stratified and image-level disjoint.
Ground-truth metadata is written to a separate file and is never part of the
inference manifest.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rpds.data.sample_selector import (  # noqa: E402
    load_annotations,
    select_samples,
    target_area_percentile,
    write_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--val-annotation",
        default=str(PROJECT_ROOT / "data/AerialVG/annotation/vg_val_odvg.jsonl"),
    )
    parser.add_argument(
        "--test-annotation",
        default=str(PROJECT_ROOT / "data/AerialVG/annotation/vg_test_odvg.jsonl"),
    )
    parser.add_argument(
        "--images-dir", default=str(PROJECT_ROOT / "data/AerialVG/images")
    )
    parser.add_argument("--debug-count", type=int, default=20)
    parser.add_argument("--eval-count", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--manifest", default=str(PROJECT_ROOT / "results/sample_manifest.csv")
    )
    parser.add_argument(
        "--debug-manifest", default=str(PROJECT_ROOT / "results/debug_manifest.csv")
    )
    parser.add_argument(
        "--eval-manifest", default=str(PROJECT_ROOT / "results/eval_manifest.csv")
    )
    parser.add_argument(
        "--metadata", default=str(PROJECT_ROOT / "results/sample_metadata.json")
    )
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    if not images_dir.exists():
        raise SystemExit(f"images dir not found: {images_dir}")
    existing = {p.name for p in images_dir.glob("*") if p.is_file()}
    print(f"[info] images on disk: {len(existing)}")

    def image_exists(filename: str) -> bool:
        return filename in existing

    raw_eval = load_annotations(args.test_annotation, split="test")
    raw_debug = load_annotations(args.val_annotation, split="val")
    eval_records = [r for r in raw_eval if r.caption.strip()]
    debug_records = [r for r in raw_debug if r.caption.strip()]
    print(f"[info] test records: {len(eval_records)} (excluded empty captions: {len(raw_eval) - len(eval_records)})")
    print(f"[info] val records:  {len(debug_records)} (excluded empty captions: {len(raw_debug) - len(debug_records)})")

    small_threshold = target_area_percentile(eval_records, 10.0)
    selected_eval, selected_debug = select_samples(
        eval_records,
        debug_records,
        eval_count=args.eval_count,
        debug_count=args.debug_count,
        seed=args.seed,
        image_exists=image_exists,
    )
    if len(selected_eval) < args.eval_count:
        raise SystemExit(
            f"only {len(selected_eval)} eval samples available with images "
            f"(requested {args.eval_count})"
        )
    if len(selected_debug) < args.debug_count:
        raise SystemExit(
            f"only {len(selected_debug)} debug samples available with images "
            f"(requested {args.debug_count})"
        )

    eval_images = {r.filename for r in selected_eval}
    debug_images = {r.filename for r in selected_debug}
    overlap = eval_images & debug_images
    if overlap:
        raise RuntimeError(f"debug/eval image overlap: {sorted(overlap)[:5]}")

    write_manifest(
        selected_eval, images_dir, args.manifest, split_name="eval", append=False
    )
    write_manifest(
        selected_debug, images_dir, args.manifest, split_name="debug", append=True
    )
    write_manifest(selected_eval, images_dir, args.eval_manifest, split_name="eval")
    write_manifest(selected_debug, images_dir, args.debug_manifest, split_name="debug")

    combined_metadata = []
    for prefix, records in [("eval", selected_eval), ("debug", selected_debug)]:
        for record in records:
            combined_metadata.append(
                {
                    "sample_id": f"{prefix}_{record.split}_{record.index:05d}",
                    "role": prefix,
                    "split": record.split,
                    "filename": record.filename,
                    "width": record.width,
                    "height": record.height,
                    "caption": record.caption,
                    "num_regions": record.num_regions,
                    "stratum": record.stratum(small_threshold),
                    "target_phrase": record.target_phrase,
                    "anchor_phrases": record.anchor_phrases,
                    "relations": record.relations,
                    "target_bbox_xyxy_px": record.target_bbox_px,
                    "target_bbox_cxcywh_norm": record.target_bbox_norm_cxcywh.tolist(),
                    "target_relative_area": record.target_relative_area,
                    "regions": record.regions,
                }
            )
    metadata_path = Path(args.metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(combined_metadata, indent=2, ensure_ascii=False))

    summary = {
        "eval_count": len(selected_eval),
        "debug_count": len(selected_debug),
        "eval_images": len(eval_images),
        "debug_images": len(debug_images),
        "image_overlap": len(overlap),
        "small_target_threshold": small_threshold,
        "eval_strata": dict(Counter(r.stratum(small_threshold) for r in selected_eval)),
        "debug_strata": dict(Counter(r.stratum(small_threshold) for r in selected_debug)),
        "eval_regions": dict(Counter(r.num_regions for r in selected_eval)),
        "debug_regions": dict(Counter(r.num_regions for r in selected_debug)),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[written] {args.manifest}")
    print(f"[written] {args.eval_manifest}")
    print(f"[written] {args.debug_manifest}")
    print(f"[written] {args.metadata}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
