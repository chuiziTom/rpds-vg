#!/usr/bin/env python3
"""Validate the downloaded AerialVG dataset and write a factual report.

Checks:
  * every annotation line parses and has a non-empty first region
  * image files exist for every referenced filename
  * bbox coordinates are xyxy, ordered, and inside the image
  * split-level image overlap (val/test share images)
  * region-count, relation and target-area statistics
  * a sample of image dimensions matches the annotation width/height
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rpds.data.sample_selector import load_annotations, target_area_percentile  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotation-dir", default=str(PROJECT_ROOT / "data/AerialVG/annotation")
    )
    parser.add_argument(
        "--images-dir", default=str(PROJECT_ROOT / "data/AerialVG/images")
    )
    parser.add_argument(
        "--report", default=str(PROJECT_ROOT / "reports/dataset_report.md")
    )
    parser.add_argument(
        "--stats", default=str(PROJECT_ROOT / "reports/dataset_stats.json")
    )
    parser.add_argument("--dimension-check", type=int, default=50)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    ann_dir = Path(args.annotation_dir)
    images_dir = Path(args.images_dir)
    if not ann_dir.exists() or not images_dir.exists():
        raise SystemExit(f"missing dataset dirs: {ann_dir} / {images_dir}")

    existing = {p.name for p in images_dir.glob("*") if p.is_file()}
    stats: dict = {"images_on_disk": len(existing), "splits": {}}
    all_image_sets: dict[str, set[str]] = {}
    records_by_split: dict[str, list] = {}
    problems: list[str] = []

    for split in ["val", "test", "train"]:
        anno = ann_dir / f"vg_{split}_odvg.jsonl"
        if not anno.exists():
            problems.append(f"missing annotation file: {anno}")
            continue
        records = load_annotations(anno, split=split)
        records_by_split[split] = records
        filenames = [r.filename for r in records]
        unique = set(filenames)
        all_image_sets[split] = unique
        missing = sorted(unique - existing)

        bad_boxes = 0
        bad_order = 0
        empty_caption = 0
        first_has_relation = 0
        for record in records:
            if not record.caption.strip():
                empty_caption += 1
            if record.regions[0].get("realation"):
                first_has_relation += 1
            for region in record.regions:
                x1, y1, x2, y2 = [float(v) for v in region["bbox"]]
                if not (x1 < x2 and y1 < y2):
                    bad_order += 1
                if not (
                    -1.0 <= x1 and -1.0 <= y1 and x2 <= record.width + 1 and y2 <= record.height + 1
                ):
                    bad_boxes += 1

        small_threshold = target_area_percentile(records, 10.0)
        strata = Counter(record.stratum(small_threshold) for record in records)
        split_stats = {
            "records": len(records),
            "unique_images": len(unique),
            "missing_images": len(missing),
            "missing_sample": missing[:10],
            "multi_annotation_images": len(filenames) - len(unique),
            "regions_per_record": dict(
                sorted(Counter(r.num_regions for r in records).items())
            ),
            "strata": dict(strata),
            "relations": dict(
                Counter(
                    relation
                    for r in records
                    for relation in r.relations
                ).most_common(12)
            ),
            "target_area_p10": small_threshold,
            "target_area_median": float(
                np.median([r.target_relative_area for r in records])
            ),
            "empty_caption": empty_caption,
            "first_region_has_relation": first_has_relation,
            "bbox_bad_order": bad_order,
            "bbox_out_of_bounds": bad_boxes,
        }
        stats["splits"][split] = split_stats
        if missing and not args.allow_missing:
            problems.append(f"{split}: {len(missing)} missing images")

    overlaps = {}
    names = sorted(all_image_sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlaps[f"{left}&{right}"] = len(
                all_image_sets[left] & all_image_sets[right]
            )
    stats["split_image_overlap"] = overlaps

    # Dimension spot-check: annotation width/height must match the JPEG.
    dimension_mismatch = 0
    checked = 0
    for split, records in records_by_split.items():
        for record in records[: args.dimension_check]:
            path = images_dir / record.filename
            if not path.exists():
                continue
            with Image.open(path) as image:
                width, height = image.size
            checked += 1
            if (width, height) != (record.width, record.height):
                dimension_mismatch += 1
    stats["dimension_check"] = {"checked": checked, "mismatch": dimension_mismatch}

    stats_path = Path(args.stats)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    lines = [
        "# AerialVG 数据集核查报告",
        "",
        f"- 标注目录：`{ann_dir}`",
        f"- 图片目录：`{images_dir}`",
        f"- 磁盘图片数：{len(existing)}",
        f"- 尺寸抽检：{checked} 张，不匹配 {dimension_mismatch} 张",
        "",
    ]
    for split, s in stats["splits"].items():
        lines += [
            f"## {split}",
            "",
            f"- 记录数：{s['records']}（唯一图片 {s['unique_images']}，同一图片多条标注 {s['multi_annotation_images']}）",
            f"- 缺失图片：{s['missing_images']}",
            f"- 区域数分布：{s['regions_per_record']}",
            f"- 分层分布：{s['strata']}",
            f"- 目标相对面积：p10={s['target_area_p10']:.5f}，median={s['target_area_median']:.5f}",
            f"- bbox 顺序错误：{s['bbox_bad_order']}；越界：{s['bbox_out_of_bounds']}",
            f"- 首区域带 relation：{s['first_region_has_relation']}；空 caption：{s['empty_caption']}",
            "",
        ]
    lines += [
        "## 拆分图像重叠",
        "",
        *[f"- {k}: {v}" for k, v in overlaps.items()],
        "",
        "## 结论",
        "",
        "PASS" if not problems else "FAIL:\n" + "\n".join(f"- {p}" for p in problems),
        "",
    ]
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"[written] {stats_path}")
    print(f"[written] {report_path}")
    if problems:
        print("[FAIL]", problems)
        return 1
    print("[PASS] dataset checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
