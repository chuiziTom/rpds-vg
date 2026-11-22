#!/usr/bin/env python3
"""Phase 2: parse instructions, detect instances, segment them, assign roles.

All five suppression experiments share the per-sample JSON and packed mask
cache produced here. Ground truth is never read by this script; it only reads
the inference manifest (sample_id, image_path, instruction).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rpds.language.qwen_parser import QwenParseConfig, QwenParser  # noqa: E402
from rpds.language.rule_parser import parse_instruction  # noqa: E402
from rpds.perception.grounding_dino import (  # noqa: E402
    DetectedInstance,
    GroundingDINODetector,
    build_prompts,
)
from rpds.perception.instance_cache import (  # noqa: E402
    DETECTOR_VERSION,
    PARSER_VERSION,
    QWEN_PARSER_VERSION,
    ROLE_ASSIGNMENT_VERSION,
    SAM_VERSION,
    SIGLIP2_VERSION,
    JsonCache,
    detector_key,
    image_hash,
    pipeline_key,
    role_assignment_key,
)
from rpds.perception.sam2 import Sam2Segmenter  # noqa: E402
from rpds.relation.role_assignment import (  # noqa: E402
    Instance,
    RoleConfig,
    assign_roles,
)


def _load_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def _load_revisions() -> tuple[str | None, str | None, str | None]:
    det = json.loads((PROJECT_ROOT / "reports/model_download.json").read_text())
    qwen_path = PROJECT_ROOT / "reports/model_download_qwen.json"
    qwen = json.loads(qwen_path.read_text()) if qwen_path.exists() else {"models": {}}
    return (
        det["models"]["grounding-dino-tiny"]["revision"],
        det["models"]["sam2.1-hiera-base-plus"]["revision"],
        qwen["models"].get("qwen3-4b-instruct-2507", {}).get("revision"),
    )


def _save_masks(path: Path, masks: dict[int, np.ndarray], shape: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        str(instance_id): np.packbits(mask.astype(np.uint8).reshape(-1))
        for instance_id, mask in masks.items()
    }
    payload["_shape"] = np.asarray(shape, dtype=np.int64)
    np.savez_compressed(path, **payload)


def load_masks(path: Path) -> dict[int, np.ndarray]:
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "results/eval_manifest.csv"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results/instances_eval"))
    parser.add_argument("--mask-dir", default=str(PROJECT_ROOT / "cache/masks_eval"))
    parser.add_argument("--detector-config", default=str(PROJECT_ROOT / "configs/detector.yaml"))
    parser.add_argument("--suppression-config", default=str(PROJECT_ROOT / "configs/suppression.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-qwen", action="store_true")
    parser.add_argument("--force", action="store_true", help="Ignore existing per-sample JSON.")
    parser.add_argument(
        "--combined-detections", default=str(PROJECT_ROOT / "results/detector_results.json")
    )
    parser.add_argument(
        "--combined-roles", default=str(PROJECT_ROOT / "results/instance_roles.json")
    )
    args = parser.parse_args()

    det_cfg = _load_yaml(Path(args.detector_config))
    sup_cfg = _load_yaml(Path(args.suppression_config))
    vocabulary = list(det_cfg["vocabulary"])
    det_revision, sam_revision, qwen_revision = _load_revisions()

    rows = list(csv.DictReader(Path(args.manifest).open()))
    if args.limit:
        rows = rows[: args.limit]
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = Path(args.mask_dir).resolve()
    mask_dir.mkdir(parents=True, exist_ok=True)

    detector = GroundingDINODetector(
        model_id=det_cfg["model_id"],
        revision=det_revision,
        device=args.device,
        box_threshold=float(det_cfg["box_threshold"]),
        text_threshold=float(det_cfg["text_threshold"]),
        nms_iou_threshold=float(det_cfg["nms_iou_threshold"]),
        max_instances=int(det_cfg["max_instances_per_image"]),
    )
    segmenter = Sam2Segmenter(
        model_id="facebook/sam2.1-hiera-base-plus",
        revision=sam_revision,
        device=args.device,
    )
    qwen = None
    if not args.no_qwen:
        qwen = QwenParser(
            QwenParseConfig(
                model_id="Qwen/Qwen3-4B-Instruct-2507",
                revision=qwen_revision,
                device=args.device,
            ),
            cache=JsonCache(PROJECT_ROOT / "cache", "parser"),
        )
    detector_cache = JsonCache(PROJECT_ROOT / "cache", "detector")

    role_cfg = RoleConfig(
        **{
            key: float(value)
            for key, value in sup_cfg["role_thresholds"].items()
            if key in RoleConfig.__dataclass_fields__
        }
    )
    role_cfg_dict = {
        key: getattr(role_cfg, key) for key in RoleConfig.__dataclass_fields__
    }
    pipeline_config = {
        "parser_version": PARSER_VERSION,
        "qwen_parser_version": QWEN_PARSER_VERSION,
        "detector_version": DETECTOR_VERSION,
        "detector_model": det_cfg["model_id"],
        "detector_revision": det_revision,
        "box_threshold": float(det_cfg["box_threshold"]),
        "text_threshold": float(det_cfg["text_threshold"]),
        "nms_iou_threshold": float(det_cfg["nms_iou_threshold"]),
        "max_instances": int(det_cfg["max_instances_per_image"]),
        "vocabulary": vocabulary,
        "sam_version": SAM_VERSION,
        "sam2_model": "facebook/sam2.1-hiera-base-plus",
        "sam2_revision": sam_revision,
        "siglip2_version": SIGLIP2_VERSION,
        "siglip2_revision": None,
        "role_assignment_version": ROLE_ASSIGNMENT_VERSION,
        "role_config": role_cfg_dict,
    }
    pipeline_hash = pipeline_key(pipeline_config)
    parse_counts = Counter()
    records = []
    errors = []
    started_all = time.perf_counter()

    for index, row in enumerate(rows, start=1):
        sample_id = row["sample_id"]
        image_path = Path(row["image_path"])
        instruction = row["instruction"]
        record = {
            "sample_id": sample_id,
            "image_path": str(image_path),
            "instruction": instruction,
            "status": "ok",
            "error": None,
        }
        try:
            image = Image.open(image_path).convert("RGB")
            img_hash = image_hash(image)
            sample_json = output_dir / f"{sample_id}.json"
            if sample_json.exists() and not args.force:
                existing = json.loads(sample_json.read_text())
                if (
                    existing.get("image_hash") == img_hash
                    and existing.get("config", {}).get("pipeline_hash")
                    == pipeline_hash
                    and existing.get("config", {}).get("detector_revision")
                    == det_revision
                    and existing.get("config", {}).get("sam2_revision")
                    == sam_revision
                    and existing.get("config", {}).get("role_assignment_version")
                    == ROLE_ASSIGNMENT_VERSION
                ):
                    existing["status"] = "ok"
                    existing.setdefault("error", None)
                    records.append(existing)
                    parse_counts[existing["parse"]["parse_status"]] += 1
                    print(f"[{index}/{len(rows)}] {sample_id}: cached", flush=True)
                    continue

            timings = {}
            t0 = time.perf_counter()
            parsed = parse_instruction(instruction)
            rule_status = parsed.parse_status
            if rule_status != "ok" and qwen is not None:
                qwen_parsed = qwen.parse(instruction)
                if qwen_parsed.parse_status in {"ok", "no_anchor"} and qwen_parsed.target:
                    parsed = qwen_parsed
            timings["parse_seconds"] = round(time.perf_counter() - t0, 3)
            parse_counts[parsed.parse_status] += 1

            prompt, _ = build_prompts(parsed, vocabulary)
            key = detector_key(
                image,
                prompt,
                detector.model_id,
                det_revision,
                detector.box_threshold,
                detector.text_threshold,
                detector.nms_iou_threshold,
                detector.max_instances,
            )
            cached = detector_cache.get(key)
            t0 = time.perf_counter()
            if cached is not None:
                detections = [
                    DetectedInstance(**item) for item in cached["instances"]
                ]
                det_meta = cached["meta"]
            else:
                detections, det_meta = detector.detect(image, parsed, vocabulary)
                detector_cache.set(
                    key,
                    {
                        "instances": [item.to_dict() for item in detections],
                        "meta": det_meta,
                    },
                )
            timings["detect_seconds"] = round(time.perf_counter() - t0, 3)

            t0 = time.perf_counter()
            segments, seg_meta = segmenter.segment(image, detections)
            timings["segment_seconds"] = round(time.perf_counter() - t0, 3)

            t0 = time.perf_counter()
            instances = [
                Instance(
                    instance_id=item.instance_id,
                    category=item.category,
                    bbox=item.bbox,
                    detection_confidence=item.detection_confidence,
                    phrase=item.phrase,
                    phrase_scores=item.phrase_scores,
                )
                for item in segments
            ]
            roles = assign_roles(
                parsed,
                instances,
                config=role_cfg,
                image_width=image.width,
                image_height=image.height,
            )
            role_cache_key = role_assignment_key(
                image=image,
                instruction=instruction,
                parser_version=parsed.parser_version,
                detector_revision=det_revision,
                siglip2_revision=None,
                sam_revision=sam_revision,
                role_config=role_cfg_dict,
            )
            timings["roles_seconds"] = round(time.perf_counter() - t0, 3)

            mask_path = mask_dir / f"{sample_id}.npz"
            _save_masks(
                mask_path,
                {item.instance_id: item.mask for item in segments},
                (image.height, image.width),
            )

            record.update(
                {
                    "image_hash": img_hash,
                    "image_width": image.width,
                    "image_height": image.height,
                    "parse": parsed.to_dict(),
                    "parse_rule_status": rule_status,
                    "detector_meta": det_meta,
                    "segmenter_meta": seg_meta,
                    "instances": [item.to_dict() for item in segments],
                    "roles": [role.to_dict() for role in roles],
                    "mask_file": str(mask_path.relative_to(PROJECT_ROOT)),
                    "role_cache_key": role_cache_key,
                    "timings": timings,
                    "config": {
                        "pipeline_hash": pipeline_hash,
                        "pipeline_config": pipeline_config,
                        "parser_version": parsed.parser_version,
                        "detector_version": DETECTOR_VERSION,
                        "detector_model": detector.model_id,
                        "detector_revision": det_revision,
                        "box_threshold": detector.box_threshold,
                        "text_threshold": detector.text_threshold,
                        "nms_iou_threshold": detector.nms_iou_threshold,
                        "max_instances": detector.max_instances,
                        "sam_version": SAM_VERSION,
                        "sam2_model": segmenter.model_id,
                        "sam2_revision": sam_revision,
                        "siglip2_version": SIGLIP2_VERSION,
                        "siglip2_revision": None,
                        "role_assignment_version": ROLE_ASSIGNMENT_VERSION,
                        "role_thresholds": role_cfg_dict,
                    },
                }
            )
            sample_json.write_text(json.dumps(record, indent=2, ensure_ascii=False))
            records.append(record)
            print(
                f"[{index}/{len(rows)}] {sample_id}: ok "
                f"parse={parsed.parse_status} det={len(segments)} "
                f"targets={sum(r.target_score >= role_cfg.target_min_score for r in roles)} "
                f"anchors={sum(r.anchor_score >= role_cfg.anchor_min_score for r in roles)}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - recorded, never silent
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            errors.append({"sample_id": sample_id, "error": record["error"]})
            records.append(record)
            print(f"[{index}/{len(rows)}] {sample_id}: ERROR {record['error']}", flush=True)

    ok_records = [r for r in records if r.get("status") == "ok"]
    combined_det = {
        "samples": {
            r["sample_id"]: {
                "instruction": r["instruction"],
                "detector_meta": r["detector_meta"],
                "instances": r["instances"],
            }
            for r in ok_records
        }
    }
    combined_roles = {
        "samples": {
            r["sample_id"]: {
                "instruction": r["instruction"],
                "parse": r["parse"],
                "parse_rule_status": r["parse_rule_status"],
                "roles": r["roles"],
            }
            for r in ok_records
        }
    }
    Path(args.combined_detections).resolve().parent.mkdir(parents=True, exist_ok=True)
    Path(args.combined_detections).write_text(json.dumps(combined_det, ensure_ascii=False))
    Path(args.combined_roles).write_text(json.dumps(combined_roles, ensure_ascii=False))

    summary = {
        "manifest": args.manifest,
        "num_rows": len(rows),
        "num_ok": len(ok_records),
        "num_error": len(errors),
        "errors": errors,
        "parse_status_counts": dict(parse_counts),
        "mean_detections": round(
            float(np.mean([len(r["instances"]) for r in ok_records])), 2
        )
        if ok_records
        else 0.0,
        "mean_target_candidates": round(
            float(
                np.mean(
                    [
                        sum(
                            role["target_score"] >= role_cfg.target_min_score
                            for role in r["roles"]
                        )
                        for r in ok_records
                    ]
                )
            ),
            2,
        )
        if ok_records
        else 0.0,
        "mean_anchor_candidates": round(
            float(
                np.mean(
                    [
                        sum(
                            role["anchor_score"] >= role_cfg.anchor_min_score
                            for role in r["roles"]
                        )
                        for r in ok_records
                    ]
                )
            ),
            2,
        )
        if ok_records
        else 0.0,
        "wall_seconds": round(time.perf_counter() - started_all, 1),
        "config": {
            "detector_revision": det_revision,
            "sam2_revision": sam_revision,
            "qwen_revision": qwen_revision,
            "role_thresholds": {
                key: getattr(role_cfg, key)
                for key in RoleConfig.__dataclass_fields__
            },
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
