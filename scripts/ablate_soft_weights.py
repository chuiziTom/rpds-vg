#!/usr/bin/env python3
"""Debug-only ablation: do context/uncertain soft weights cause the RPDS drop?

Two-pass design: predictions for every variant are produced first, then GT is
loaded and evaluated. This is a diagnostic on the debug split, never used to
tune the 150-sample test experiment.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rpds.evaluation.metrics import normalize_xyxy_pixels, topk_metrics  # noqa: E402
from rpds.grounding.aerialvg_adapter import AerialVGAdapter  # noqa: E402
from rpds.relation.role_assignment import InstanceRole  # noqa: E402
from rpds.suppression.common import MaskInstance  # noqa: E402
from rpds.suppression.soft_mask import (  # noqa: E402
    apply_soft_mask,
    weights_from_roles,
)

VARIANTS = {
    "original": None,
    "ctx0.7_unc0.7": (0.7, 0.7),
    "ctx1.0_unc0.7": (1.0, 0.7),
    "ctx1.0_unc1.0": (1.0, 1.0),
    "ctx0.7_unc1.0": (0.7, 1.0),
}


def _load_masks(path: Path) -> dict[int, np.ndarray]:
    data = np.load(path)
    height, width = [int(v) for v in data["_shape"]]
    out = {}
    for key in data.files:
        if key == "_shape":
            continue
        out[int(key)] = (
            np.unpackbits(data[key], count=height * width)
            .reshape(height, width)
            .astype(bool)
        )
    return out


def _role_obj(role: dict) -> InstanceRole:
    return InstanceRole(
        instance_id=role["instance_id"],
        target_score=role["target_score"],
        anchor_score=role["anchor_score"],
        context_score=role["context_score"],
        distractor_score=role["distractor_score"],
        uncertainty=role["uncertainty"],
        roles=role["roles"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "results/debug_manifest.csv"))
    parser.add_argument("--instances-dir", default=str(PROJECT_ROOT / "results/instances_debug"))
    parser.add_argument("--mask-dir", default=str(PROJECT_ROOT / "cache/masks_debug"))
    parser.add_argument("--metadata", default=str(PROJECT_ROOT / "results/sample_metadata.json"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "results/debug_soft_weight_ablation.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = list(csv.DictReader(Path(args.manifest).open()))
    adapter = AerialVGAdapter(
        repo=str(PROJECT_ROOT / "third_party/AerialVG"),
        checkpoint=str(PROJECT_ROOT / "checkpoints/aerialvg.pth"),
        device="cuda:0",
        terminal_punctuation_workaround=True,
    )

    # Pass 1: predictions only.
    predictions: dict[str, dict] = {}
    for index, row in enumerate(rows, start=1):
        sample_id = row["sample_id"]
        prepared = json.loads(
            (Path(args.instances_dir) / f"{sample_id}.json").read_text()
        )
        masks = _load_masks(Path(args.mask_dir) / f"{sample_id}.npz")
        image = Image.open(prepared["image_path"]).convert("RGB")
        image_np = np.asarray(image)
        mask_instances = [
            MaskInstance(item["instance_id"], masks[item["instance_id"]])
            for item in prepared["instances"]
            if item["instance_id"] in masks
        ]
        sample_predictions = {}
        for name, weights_pair in VARIANTS.items():
            if weights_pair is None:
                cond_image = image
            else:
                context_weight, uncertain_weight = weights_pair
                weights, protect_ids = weights_from_roles(
                    [_role_obj(r) for r in prepared["roles"]],
                    target_min=0.20,
                    anchor_min=0.15,
                    distractor_min=0.50,
                    target_weight=1.0,
                    anchor_weight=1.0,
                    distractor_weight=0.2,
                    uncertain_weight=uncertain_weight,
                    context_weight=context_weight,
                )
                soft_image, _, _ = apply_soft_mask(
                    image_np,
                    mask_instances,
                    weights,
                    protect_ids,
                    neutral_mode="local_blur",
                    blur_kernel=31,
                )
                cond_image = Image.fromarray(soft_image)
            prediction = adapter.predict(
                cond_image, row["instruction"], sample_id=sample_id, topk=5
            )
            sample_predictions[name] = prediction.to_json()
        predictions[sample_id] = sample_predictions
        print(f"[{index}/{len(rows)}] {sample_id}: predicted", flush=True)

    # Pass 2: load GT only now.
    metadata = {
        item["sample_id"]: item for item in json.loads(Path(args.metadata).read_text())
    }
    per_variant: dict[str, list[dict]] = {name: [] for name in VARIANTS}
    for sample_id, sample_predictions in predictions.items():
        meta = metadata[sample_id]
        gt_box = normalize_xyxy_pixels(
            meta["regions"][0]["bbox"], meta["width"], meta["height"]
        )
        for name, prediction in sample_predictions.items():
            metrics = topk_metrics(
                np.asarray(prediction["boxes_cxcywh_norm"]), gt_box, topk=5
            )
            per_variant[name].append({"sample_id": sample_id, **metrics.__dict__})

    summary = {}
    for name, items in per_variant.items():
        summary[name] = {
            "n": len(items),
            "top1_acc": float(np.mean([x["top1_acc"] for x in items])),
            "top5_acc": float(np.mean([x["topk_acc"] for x in items])),
            "mean_iou": float(np.mean([x["top1_iou"] for x in items])),
        }
    baseline_iou = {x["sample_id"]: x["top1_iou"] for x in per_variant["original"]}
    for name, items in per_variant.items():
        deltas = [x["top1_iou"] - baseline_iou[x["sample_id"]] for x in items]
        summary[name]["delta_iou_vs_original"] = float(np.mean(deltas))
        summary[name]["wins_vs_original"] = sum(d > 1e-9 for d in deltas)
        summary[name]["losses_vs_original"] = sum(d < -1e-9 for d in deltas)

    Path(args.output).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[written] {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
