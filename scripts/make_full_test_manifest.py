#!/usr/bin/env python3
"""Write an inference manifest and evaluation metadata for the full test split.

Used to validate the evaluation pipeline against the paper's reported
Top-1 / Top-5 numbers. This is a baseline sanity check, not the 150-sample MVE
experiment set.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rpds.data.sample_selector import load_annotations  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotation",
        default=str(PROJECT_ROOT / "data/AerialVG/annotation/vg_test_odvg.jsonl"),
    )
    parser.add_argument(
        "--images-dir", default=str(PROJECT_ROOT / "data/AerialVG/images")
    )
    parser.add_argument(
        "--manifest", default=str(PROJECT_ROOT / "results/full_test_manifest.csv")
    )
    parser.add_argument(
        "--metadata", default=str(PROJECT_ROOT / "results/full_test_metadata.json")
    )
    args = parser.parse_args()

    records = [r for r in load_annotations(args.annotation, split="test") if r.caption.strip()]
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["sample_id", "image_path", "instruction", "split"]
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "sample_id": f"full_test_{record.index:05d}",
                    "image_path": str(Path(args.images_dir) / record.filename),
                    "instruction": record.caption,
                    "split": "test",
                }
            )
    metadata = [
        {
            "sample_id": f"full_test_{record.index:05d}",
            "role": "full_test",
            "split": "test",
            "filename": record.filename,
            "width": record.width,
            "height": record.height,
            "caption": record.caption,
            "num_regions": record.num_regions,
            "target_bbox_xyxy_px": record.target_bbox_px,
            "target_bbox_cxcywh_norm": record.target_bbox_norm_cxcywh.tolist(),
            "target_relative_area": record.target_relative_area,
        }
        for record in records
    ]
    Path(args.metadata).write_text(json.dumps(metadata, ensure_ascii=False))
    print(f"[written] {manifest_path} ({len(records)} rows)")
    print(f"[written] {args.metadata}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
