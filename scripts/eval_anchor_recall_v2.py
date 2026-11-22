#!/usr/bin/env python3
"""Phase 0 diagnostic: corrected Anchor Recall on cached v1 detections.

No perception model is re-run. The script re-parses instructions with the
fixed parser and re-assigns roles with the v2 logic on the cached Grounding
DINO detections, then matches every auxiliary GT region to a parsed anchor.
GT is loaded only after all role assignments exist.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rpds.evaluation.anchor_matching import (  # noqa: E402
    anchor_candidate_recall,
    candidate_recall,
    match_anchors,
)
from rpds.language.rule_parser import parse_instruction  # noqa: E402
from rpds.relation.role_assignment import (  # noqa: E402
    Instance,
    RoleConfig,
    assign_roles,
)


def _load_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--instances-dir", default=str(PROJECT_ROOT / "results/instances_eval")
    )
    parser.add_argument(
        "--metadata", default=str(PROJECT_ROOT / "results/sample_metadata.json")
    )
    parser.add_argument(
        "--old-predictions",
        default=str(PROJECT_ROOT / "results/experiment_predictions.json"),
    )
    parser.add_argument(
        "--suppression-config",
        default=str(PROJECT_ROOT / "configs/suppression.yaml"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "results/v2_phase0_anchor_recall.json"),
    )
    args = parser.parse_args()

    suppression = _load_yaml(Path(args.suppression_config))
    role_cfg = RoleConfig(
        **{
            key: float(value)
            for key, value in suppression["role_thresholds"].items()
            if key in RoleConfig.__dataclass_fields__
        }
    )

    # Pass 1: parse + roles only. No GT is touched.
    records = []
    for path in sorted(Path(args.instances_dir).glob("eval_test_*.json")):
        prepared = json.loads(path.read_text())
        instruction = prepared["instruction"]
        parsed = parse_instruction(instruction)
        instances = [
            Instance(
                instance_id=item["instance_id"],
                category=item["category"],
                bbox=item["bbox"],
                detection_confidence=item["detection_confidence"],
                phrase=item.get("phrase", ""),
                phrase_scores=item.get("phrase_scores", {}),
            )
            for item in prepared["instances"]
        ]
        roles = assign_roles(
            parsed,
            instances,
            config=role_cfg,
            image_width=prepared["image_width"],
            image_height=prepared["image_height"],
        )
        target_ids = [
            role.instance_id
            for role in roles
            if role.target_score >= role_cfg.target_min_score
        ]
        anchor_ids = [
            role.instance_id
            for role in roles
            if role.anchor_score >= role_cfg.anchor_min_score
        ]
        old_roles = prepared.get("roles", [])
        records.append(
            {
                "sample_id": prepared["sample_id"],
                "instruction": instruction,
                "parsed": parsed,
                "bboxes": {
                    item.instance_id: item.bbox for item in instances
                },
                "target_ids": target_ids,
                "anchor_ids": anchor_ids,
                "num_target_candidates": len(target_ids),
                "num_anchor_candidates": len(anchor_ids),
                "old_num_target_candidates": sum(
                    role["target_score"] >= role_cfg.target_min_score
                    for role in old_roles
                ),
                "old_num_anchor_candidates": sum(
                    role["anchor_score"] >= role_cfg.anchor_min_score
                    for role in old_roles
                ),
                "relation_uncertain": any(
                    role.relation_uncertain for role in roles
                ),
            }
        )

    # Pass 2: GT is loaded only now.
    metadata = {
        item["sample_id"]: item
        for item in json.loads(Path(args.metadata).read_text())
    }
    old_predictions = {}
    old_path = Path(args.old_predictions)
    if old_path.exists():
        old_payload = json.loads(old_path.read_text())
        old_predictions = {
            item["sample_id"]: item
            for item in old_payload.get("samples", [])
            if item.get("status") == "ok"
        }

    per_sample = []
    total_matched = 0
    total_hits = 0
    target_hits = 0
    samples_with_anchor_gt = 0
    samples_with_matched_anchor = 0
    old_recalls = []
    old_ious = []
    unmatched_gt_total = 0
    unmatched_anchor_total = 0

    for record in records:
        meta = metadata[record["sample_id"]]
        regions = meta["regions"]
        parsed = record["parsed"]
        match_result = match_anchors(parsed, regions)
        anchor_result = anchor_candidate_recall(
            record["bboxes"], record["anchor_ids"], match_result.matches
        )
        target_iou, _ = candidate_recall(
            record["bboxes"], record["target_ids"], regions[0]["bbox"]
        )
        target_hit = target_iou > 0.5
        target_hits += int(target_hit)
        total_matched += anchor_result["num_matched_anchors"]
        total_hits += anchor_result["hits"]
        samples_with_anchor_gt += int(len(regions) > 1)
        samples_with_matched_anchor += int(anchor_result["num_matched_anchors"] > 0)
        unmatched_gt_total += len(match_result.unmatched_gt_indices)
        unmatched_anchor_total += len(match_result.unmatched_anchor_indices)

        old = old_predictions.get(record["sample_id"], {})
        old_recall = old.get("anchor_candidate_recall_iou")
        if old_recall is not None:
            old_recalls.append(float(old_recall))
            old_ious.append(float(old_recall))

        per_sample.append(
            {
                "sample_id": record["sample_id"],
                "instruction": record["instruction"],
                "num_regions": len(regions),
                "parse_status": parsed.parse_status,
                "parser": parsed.parser,
                "parser_version": parsed.parser_version,
                "num_parsed_anchors": len(parsed.anchors),
                "num_matched_anchors": anchor_result["num_matched_anchors"],
                "anchor_hits": anchor_result["hits"],
                "anchor_recall": anchor_result["recall"],
                "target_candidate_iou": round(target_iou, 4),
                "target_candidate_hit": target_hit,
                "num_target_candidates": record["num_target_candidates"],
                "num_anchor_candidates": record["num_anchor_candidates"],
                "old_num_target_candidates": record["old_num_target_candidates"],
                "old_num_anchor_candidates": record["old_num_anchor_candidates"],
                "relation_uncertain": record["relation_uncertain"],
                "unmatched_gt_indices": match_result.unmatched_gt_indices,
                "unmatched_anchor_indices": match_result.unmatched_anchor_indices,
                "matches": [match.to_dict() for match in match_result.matches],
                "anchor_details": anchor_result["details"],
                "old_anchor_candidate_recall_iou": old_recall,
            }
        )

    summary = {
        "n": len(per_sample),
        "target_candidate_recall_at_0.5": float(target_hits / len(per_sample)),
        "samples_with_anchor_gt": samples_with_anchor_gt,
        "samples_with_matched_anchor": samples_with_matched_anchor,
        "total_matched_anchors": total_matched,
        "total_anchor_hits": total_hits,
        "anchor_candidate_recall_at_0.5": float(total_hits / total_matched)
        if total_matched
        else 0.0,
        "mean_anchor_recall_per_matched_sample": float(
            np.mean(
                [
                    item["anchor_recall"]
                    for item in per_sample
                    if item["num_matched_anchors"] > 0
                ]
            )
        )
        if samples_with_matched_anchor
        else 0.0,
        "mean_target_candidates": float(
            np.mean([item["num_target_candidates"] for item in per_sample])
        ),
        "mean_anchor_candidates": float(
            np.mean([item["num_anchor_candidates"] for item in per_sample])
        ),
        "old_mean_target_candidates": float(
            np.mean([item["old_num_target_candidates"] for item in per_sample])
        ),
        "old_mean_anchor_candidates": float(
            np.mean([item["old_num_anchor_candidates"] for item in per_sample])
        ),
        "relation_uncertain_samples": int(
            sum(item["relation_uncertain"] for item in per_sample)
        ),
        "unmatched_gt_regions": unmatched_gt_total,
        "unmatched_parsed_anchors": unmatched_anchor_total,
        "old_anchor_recall_at_0.5_regions1_only": float(
            np.mean([value > 0.5 for value in old_recalls])
        )
        if old_recalls
        else None,
        "old_anchor_mean_iou_regions1_only": float(np.mean(old_ious))
        if old_ious
        else None,
    }
    output = {
        "config": {
            "role_thresholds": {
                key: getattr(role_cfg, key) for key in RoleConfig.__dataclass_fields__
            },
            "note": "Phase 0 diagnostic on cached v1 detections; no model inference.",
        },
        "summary": summary,
        "samples": per_sample,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[written] {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
