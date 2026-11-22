#!/usr/bin/env python3
"""Phase 3/4: run the five image-level conditions on prepared instances.

Conditions:
  A original          image unchanged
  B random            area/strength-matched random soft occlusion
  C target_only       hard mask, keep target candidates
  D target_anchor     hard mask, keep target + anchor candidates
  E rpds_soft         role-weighted soft suppression

All conditions use the same prepared detections/masks and the same frozen
AerialVG checkpoint. Ground truth is loaded only after every prediction for a
sample has been produced.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rpds.evaluation.anchor_matching import (  # noqa: E402
    anchor_candidate_recall,
    match_anchors,
)
from rpds.evaluation.metrics import normalize_xyxy_pixels, topk_metrics  # noqa: E402
from rpds.grounding.aerialvg_adapter import AerialVGAdapter  # noqa: E402
from rpds.language.rule_parser import parse_instruction  # noqa: E402
from rpds.suppression.common import MaskInstance, make_neutral  # noqa: E402
from rpds.suppression.hard_mask import apply_hard_mask  # noqa: E402
from rpds.suppression.random_mask import area_matched_random_mask  # noqa: E402
from rpds.suppression.soft_mask import (  # noqa: E402
    apply_soft_mask,
    build_weight_map,
    weights_from_roles,
)

CONDITIONS = ["original", "random", "target_only", "target_anchor", "rpds_soft"]


def _load_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def _load_packed_masks(path: Path) -> dict[int, np.ndarray]:
    data = np.load(path)
    height, width = [int(v) for v in data["_shape"]]
    masks = {}
    for key in data.files:
        if key == "_shape":
            continue
        masks[int(key)] = (
            np.unpackbits(data[key], count=height * width)
            .reshape(height, width)
            .astype(bool)
        )
    return masks


def _candidate_recall(
    instance_bboxes: dict[int, list[float]], ids: list[int], gt_box: np.ndarray
) -> float:
    valid = [instance_bboxes[i] for i in ids if i in instance_bboxes]
    if not valid:
        return 0.0
    boxes = np.asarray(valid, dtype=np.float32)
    from rpds.evaluation.metrics import box_iou  # noqa: PLC0415

    return float(box_iou(boxes, gt_box[None, :])[:, 0].max())


def _random_control(
    image: np.ndarray,
    target_weight_map: np.ndarray,
    seed: int,
    random_weight: float,
    neutral_mode: str,
    blur_kernel: int,
) -> tuple[np.ndarray, dict]:
    """Match E's total (1 - W) suppression strength with random regions."""
    total_loss = float((1.0 - target_weight_map).sum())
    if total_loss <= 0:
        return image.copy(), {
            "suppressed_pixels": 0,
            "weight_loss": 0.0,
            "area_pixels": 0,
            "seed": seed,
            "rects": [],
        }
    area = int(round(total_loss / max(1.0 - random_weight, 1e-6)))
    area = min(area, image.shape[0] * image.shape[1])
    result = area_matched_random_mask(
        image.shape[0], image.shape[1], area, seed=seed, num_rects=4
    )
    weight_map = np.ones(image.shape[:2], dtype=np.float32)
    weight_map[result.mask] = random_weight
    neutral = make_neutral(image, mode=neutral_mode, blur_kernel=blur_kernel)
    output = (
        weight_map[..., None] * image.astype(np.float32)
        + (1 - weight_map[..., None]) * neutral.astype(np.float32)
    )
    output = np.clip(output, 0, 255).astype(np.uint8)
    suppressed = int(result.mask.sum())
    return output, {
        "suppressed_pixels": suppressed,
        "suppression_ratio": float(suppressed / (image.shape[0] * image.shape[1])),
        "weight_loss": float((1.0 - weight_map).sum()),
        "target_weight_loss": total_loss,
        "area_pixels": suppressed,
        "random_weight": random_weight,
        "seed": seed,
        "rects": result.rects,
    }


def _draw_prediction(image: Image.Image, prediction, color: str = "#00ff00") -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    if len(prediction.boxes_xyxy):
        x1, y1, x2, y2 = prediction.boxes_xyxy[0].tolist()
        draw.rectangle([x1, y1, x2, y2], outline=color, width=max(3, out.width // 500))
        draw.text((x1 + 4, y1 + 4), f"top1 {prediction.scores[0]:.3f}", fill=color)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "results/eval_manifest.csv"))
    parser.add_argument("--metadata", default=str(PROJECT_ROOT / "results/sample_metadata.json"))
    parser.add_argument("--instances-dir", default=str(PROJECT_ROOT / "results/instances_eval"))
    parser.add_argument("--mask-dir", default=str(PROJECT_ROOT / "cache/masks_eval"))
    parser.add_argument("--suppression-config", default=str(PROJECT_ROOT / "configs/suppression.yaml"))
    parser.add_argument("--repo", default=str(PROJECT_ROOT / "third_party/AerialVG"))
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "checkpoints/aerialvg.pth"))
    parser.add_argument("--bert", default="bert-base-uncased")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "results/experiment_predictions.json"))
    parser.add_argument("--metrics-csv", default=str(PROJECT_ROOT / "results/experiment_metrics.csv"))
    parser.add_argument("--summary", default=str(PROJECT_ROOT / "results/summary.json"))
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument(
        "--visualization-dir", default=str(PROJECT_ROOT / "results/visualizations")
    )
    args = parser.parse_args()

    sup_cfg = _load_yaml(Path(args.suppression_config))
    soft_cfg = sup_cfg["soft"]
    hard_cfg = sup_cfg["hard_mask"]
    random_cfg = sup_cfg["random_mask"]
    role_cfg = sup_cfg["role_thresholds"]

    adapter = AerialVGAdapter(
        repo=args.repo,
        checkpoint=args.checkpoint,
        bert_model=args.bert,
        device=args.device,
        terminal_punctuation_workaround=True,
    )

    rows = list(csv.DictReader(Path(args.manifest).open()))
    if args.limit:
        rows = rows[: args.limit]

    results = []
    errors = []
    wall_start = time.perf_counter()
    vis_dir = Path(args.visualization_dir)
    if args.visualize:
        vis_dir.mkdir(parents=True, exist_ok=True)

    for index, row in enumerate(rows, start=1):
        sample_id = row["sample_id"]
        image_path = Path(row["image_path"])
        instruction = row["instruction"]
        record = {
            "sample_id": sample_id,
            "instruction": instruction,
            "status": "ok",
            "error": None,
        }
        try:
            instance_path = Path(args.instances_dir) / f"{sample_id}.json"
            if not instance_path.exists():
                raise FileNotFoundError(f"prepared instances missing: {instance_path}")
            prepared = json.loads(instance_path.read_text())
            mask_path = Path(args.mask_dir) / f"{sample_id}.npz"
            masks = _load_packed_masks(mask_path)
            image = Image.open(image_path).convert("RGB")
            image_np = np.asarray(image)
            instances = prepared["instances"]
            roles = prepared["roles"]

            mask_instances = [
                MaskInstance(item["instance_id"], masks[item["instance_id"]])
                for item in instances
                if item["instance_id"] in masks
            ]
            role_by_id = {role["instance_id"]: role for role in roles}
            target_ids = [
                role["instance_id"]
                for role in roles
                if role["target_score"] >= float(role_cfg["target_min_score"])
            ]
            anchor_ids = [
                role["instance_id"]
                for role in roles
                if role["anchor_score"] >= float(role_cfg["anchor_min_score"])
            ]
            no_target = len(target_ids) == 0
            skip_reason = "no_target_candidate" if no_target else None

            weights, protect_ids = weights_from_roles(
                [_role_obj(role) for role in roles],
                target_min=float(role_cfg["target_min_score"]),
                anchor_min=float(role_cfg["anchor_min_score"]),
                distractor_min=float(role_cfg["distractor_min_score"]),
                target_weight=float(soft_cfg["target_weight"]),
                anchor_weight=float(soft_cfg["anchor_weight"]),
                distractor_weight=float(soft_cfg["distractor_high_confidence_weight"]),
                uncertain_weight=float(soft_cfg["uncertain_weight"]),
                context_weight=float(soft_cfg.get("context_weight", 0.7)),
            )

            # E: role-weighted soft suppression.
            if no_target:
                soft_image = image_np
                soft_weight_map = np.ones(image_np.shape[:2], dtype=np.float32)
                soft_stats = {
                    "suppressed_pixels": 0,
                    "suppression_ratio": 0.0,
                    "weight_loss": 0.0,
                }
            else:
                soft_image, soft_weight_map, soft_stats = apply_soft_mask(
                    image_np,
                    mask_instances,
                    weights,
                    protect_ids,
                    neutral_mode=str(soft_cfg["neutral_fill"]),
                    blur_kernel=int(soft_cfg["blur_kernel"]),
                )
                soft_stats["weight_loss"] = float((1.0 - soft_weight_map).sum())

            random_seed = int(random_cfg["seed"]) + index
            if no_target:
                random_image = image_np
                random_stats = {
                    "suppressed_pixels": 0,
                    "suppression_ratio": 0.0,
                    "weight_loss": 0.0,
                    "target_weight_loss": 0.0,
                    "seed": random_seed,
                    "rects": [],
                }
            else:
                random_image, random_stats = _random_control(
                    image_np,
                    soft_weight_map,
                    seed=random_seed,
                    random_weight=float(
                        soft_cfg["distractor_high_confidence_weight"]
                    ),
                    neutral_mode=str(soft_cfg["neutral_fill"]),
                    blur_kernel=int(soft_cfg["blur_kernel"]),
                )

            # C/D hard masks.
            if no_target:
                target_only_image = image_np
                target_anchor_image = image_np
                c_stats = {"suppressed_pixels": 0, "suppression_ratio": 0.0}
                d_stats = {"suppressed_pixels": 0, "suppression_ratio": 0.0}
            else:
                target_only_image, c_stats = apply_hard_mask(
                    image_np,
                    mask_instances,
                    keep_ids=set(target_ids),
                    fill_value=int(hard_cfg["fill_value"]),
                )
                target_anchor_image, d_stats = apply_hard_mask(
                    image_np,
                    mask_instances,
                    keep_ids=set(target_ids) | set(anchor_ids),
                    fill_value=int(hard_cfg["fill_value"]),
                )

            condition_images = {
                "original": image,
                "random": Image.fromarray(random_image),
                "target_only": Image.fromarray(target_only_image),
                "target_anchor": Image.fromarray(target_anchor_image),
                "rpds_soft": Image.fromarray(soft_image),
            }
            condition_stats = {
                "random": random_stats,
                "target_only": c_stats,
                "target_anchor": d_stats,
                "rpds_soft": soft_stats,
                "original": {},
            }

            predictions = {}
            for name, cond_image in condition_images.items():
                prediction = adapter.predict(
                    cond_image,
                    instruction,
                    sample_id=sample_id,
                    topk=args.topk,
                    measure_memory=True,
                )
                predictions[name] = prediction.to_json()
            record.update(
                {
                    "parse_status": prepared["parse"]["parse_status"],
                    "parser": prepared["parse"]["parser"],
                    "parse_rule_status": prepared.get("parse_rule_status"),
                    "num_detected_instances": len(instances),
                    "num_target_candidates": len(target_ids),
                    "num_anchor_candidates": len(anchor_ids),
                    "skipped_suppression": skip_reason,
                    "condition_stats": condition_stats,
                    "predictions": predictions,
                    "instance_bboxes": {
                        str(item["instance_id"]): item["bbox"] for item in instances
                    },
                    "target_ids": target_ids,
                    "anchor_ids": anchor_ids,
                }
            )
            if args.visualize:
                for name, cond_image in condition_images.items():
                    _draw_prediction(cond_image, _prediction_proxy(predictions[name])).save(
                        vis_dir / f"{sample_id}_{name}.jpg"
                    )
            results.append(record)
            print(
                f"[{index}/{len(rows)}] {sample_id}: predictions done",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - recorded, never silent
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            errors.append({"sample_id": sample_id, "error": record["error"]})
            results.append(record)
            print(f"[{index}/{len(rows)}] {sample_id}: ERROR {record['error']}", flush=True)

    # ------------------------------------------------------------------ #
    # Evaluation phase. GT is loaded only after every prediction exists.
    # ------------------------------------------------------------------ #
    metadata = {
        item["sample_id"]: item
        for item in json.loads(Path(args.metadata).read_text())
    }
    for record in results:
        if record["status"] != "ok":
            continue
        sample_id = record["sample_id"]
        meta = metadata.get(sample_id)
        if meta is None:
            record["status"] = "error"
            record["error"] = "missing evaluation metadata"
            errors.append({"sample_id": sample_id, "error": record["error"]})
            continue
        gt_box = normalize_xyxy_pixels(
            meta["regions"][0]["bbox"], meta["width"], meta["height"]
        )
        condition_metrics = {}
        for name in CONDITIONS:
            prediction = record["predictions"][name]
            metrics = topk_metrics(
                np.asarray(prediction["boxes_cxcywh_norm"]),
                gt_box,
                topk=args.topk,
                iou_threshold=args.iou_threshold,
            )
            stats = record["condition_stats"][name]
            condition_metrics[name] = {
                **metrics.__dict__,
                "latency_ms": prediction["latency_ms"],
                "peak_gpu_mb": prediction["peak_gpu_mb"],
                "instruction_modified": prediction["instruction_modified"],
                "suppression_ratio": stats.get("suppression_ratio", 0.0),
                "suppressed_pixels": stats.get("suppressed_pixels", 0),
                "weight_loss": stats.get("weight_loss", 0.0),
            }
        instance_bboxes = {
            int(key): value for key, value in record["instance_bboxes"].items()
        }
        target_recall = _candidate_recall(
            instance_bboxes,
            record["target_ids"],
            np.asarray(meta["regions"][0]["bbox"], dtype=np.float32),
        )
        # v1 compatibility: regions[1] only. New v2 metric matches every
        # auxiliary GT region with a clear semantic correspondence.
        anchor_recall_regions1 = (
            _candidate_recall(
                instance_bboxes,
                record["anchor_ids"],
                np.asarray(meta["regions"][1]["bbox"], dtype=np.float32),
            )
            if len(meta["regions"]) > 1
            else None
        )
        parsed_eval = parse_instruction(record["instruction"])
        match_result = match_anchors(parsed_eval, meta["regions"])
        anchor_result_v2 = anchor_candidate_recall(
            instance_bboxes,
            record["anchor_ids"],
            match_result.matches,
        )
        record.update(
            {
                "stratum": meta.get("stratum"),
                "num_regions": meta.get("num_regions"),
                "target_relative_area": meta.get("target_relative_area"),
                "target_candidate_recall_iou": target_recall,
                "anchor_candidate_recall_iou": anchor_recall_regions1,
                "anchor_candidate_recall_v2": anchor_result_v2["recall"],
                "anchor_candidate_hits_v2": anchor_result_v2["hits"],
                "num_matched_anchors": anchor_result_v2["num_matched_anchors"],
                "anchor_matches": [
                    match.to_dict() for match in match_result.matches
                ],
                "unmatched_anchor_gt_indices": match_result.unmatched_gt_indices,
                "unmatched_parsed_anchor_indices": match_result.unmatched_anchor_indices,
                "metrics": condition_metrics,
            }
        )

    ok = [r for r in results if r["status"] == "ok" and "metrics" in r]
    summary = _summarize(ok, args.seed)
    output = {
        "manifest": args.manifest,
        "num_rows": len(rows),
        "num_ok": len(ok),
        "num_error": len(errors),
        "errors": errors,
        "config": {
            "seed": args.seed,
            "topk": args.topk,
            "iou_threshold": args.iou_threshold,
            "suppression": sup_cfg,
            "aerialvg_repo": str(args.repo),
            "checkpoint": str(args.checkpoint),
            "terminal_punctuation_workaround": True,
        },
        "summary": summary,
        "samples": results,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False))
    _write_csv(ok, Path(args.metrics_csv))
    Path(args.summary).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[written] {output_path}")
    print(f"[written] {args.metrics_csv}")
    print(f"[written] {args.summary}")
    print(f"[wall] {time.perf_counter() - wall_start:.1f}s")
    return 0 if not errors else 1


def _role_obj(role: dict):
    from rpds.relation.role_assignment import InstanceRole  # noqa: PLC0415

    return InstanceRole(
        instance_id=role["instance_id"],
        target_score=role["target_score"],
        anchor_score=role["anchor_score"],
        context_score=role["context_score"],
        distractor_score=role["distractor_score"],
        uncertainty=role["uncertainty"],
        roles=role["roles"],
    )


def _prediction_proxy(payload: dict):
    from types import SimpleNamespace  # noqa: PLC0415

    return SimpleNamespace(
        boxes_xyxy=np.asarray(payload["boxes_xyxy"]),
        scores=np.asarray(payload["scores"]),
    )


def _bootstrap_ci(values: list[float], seed: int, n: int = 1000) -> dict:
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.array(
        [rng.choice(arr, size=arr.size, replace=True).mean() for _ in range(n)]
    )
    return {
        "mean": float(arr.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
    }


def _summarize(ok: list[dict], seed: int) -> dict:
    summary: dict = {"conditions": {}, "paired_vs_original": {}, "by_stratum": {}}
    for condition in CONDITIONS:
        vals = [r["metrics"][condition] for r in ok]
        summary["conditions"][condition] = {
            "n": len(vals),
            "top1_acc": float(np.mean([v["top1_acc"] for v in vals])),
            "top5_acc": float(np.mean([v["topk_acc"] for v in vals])),
            "mean_iou": float(np.mean([v["top1_iou"] for v in vals])),
            "mean_latency_ms": float(np.mean([v["latency_ms"] for v in vals])),
            "mean_suppression_ratio": float(
                np.mean([v.get("suppression_ratio", 0.0) for v in vals])
            ),
            "mean_weight_loss": float(np.mean([v.get("weight_loss", 0.0) for v in vals])),
        }
    for condition in CONDITIONS[1:]:
        deltas_iou = [
            r["metrics"][condition]["top1_iou"] - r["metrics"]["original"]["top1_iou"]
            for r in ok
        ]
        deltas_acc = [
            float(r["metrics"][condition]["top1_acc"])
            - float(r["metrics"]["original"]["top1_acc"])
            for r in ok
        ]
        wins = sum(d > 1e-9 for d in deltas_iou)
        losses = sum(d < -1e-9 for d in deltas_iou)
        ties = len(deltas_iou) - wins - losses
        summary["paired_vs_original"][condition] = {
            "mean_delta_iou": float(np.mean(deltas_iou)) if deltas_iou else 0.0,
            "bootstrap_iou": _bootstrap_ci(deltas_iou, seed),
            "mean_delta_top1_acc": float(np.mean(deltas_acc)) if deltas_acc else 0.0,
            "bootstrap_top1": _bootstrap_ci(deltas_acc, seed),
            "wins": wins,
            "losses": losses,
            "ties": ties,
        }
    strata = defaultdict(lambda: defaultdict(list))
    for record in ok:
        for condition in CONDITIONS:
            strata[record.get("stratum") or "unknown"][condition].append(
                record["metrics"][condition]["top1_iou"]
            )
    for stratum, values in strata.items():
        summary["by_stratum"][stratum] = {
            condition: {
                "n": len(ious),
                "top1_iou": float(np.mean(ious)) if ious else 0.0,
            }
            for condition, ious in values.items()
        }
    return summary


def _write_csv(ok: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "stratum",
        "num_regions",
        "target_relative_area",
        "parse_status",
        "parser",
        "num_detected_instances",
        "num_target_candidates",
        "num_anchor_candidates",
        "target_candidate_recall_iou",
        "anchor_candidate_recall_iou",
        "anchor_candidate_recall_v2",
        "num_matched_anchors",
        "skipped_suppression",
    ]
    for condition in CONDITIONS:
        fieldnames += [
            f"{condition}_iou",
            f"{condition}_top1",
            f"{condition}_top5",
            f"{condition}_latency_ms",
            f"{condition}_suppression_ratio",
        ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in ok:
            row = {key: record.get(key) for key in fieldnames if key in record}
            for condition in CONDITIONS:
                metrics = record["metrics"][condition]
                row[f"{condition}_iou"] = metrics["top1_iou"]
                row[f"{condition}_top1"] = metrics["top1_acc"]
                row[f"{condition}_top5"] = metrics["topk_acc"]
                row[f"{condition}_latency_ms"] = metrics["latency_ms"]
                row[f"{condition}_suppression_ratio"] = metrics.get(
                    "suppression_ratio", 0.0
                )
            writer.writerow(row)


if __name__ == "__main__":
    raise SystemExit(main())
