#!/usr/bin/env python3
"""Generate the required success/failure case contact sheets.

GT is drawn only in the report cell; prediction cells use model outputs only.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rpds.relation.role_assignment import InstanceRole  # noqa: E402
from rpds.suppression.common import MaskInstance, make_neutral  # noqa: E402
from rpds.suppression.hard_mask import apply_hard_mask  # noqa: E402
from rpds.suppression.random_mask import area_matched_random_mask  # noqa: E402
from rpds.suppression.soft_mask import (  # noqa: E402
    apply_soft_mask,
    weights_from_roles,
)

ROLE_COLORS = {
    "target_candidate": (0, 210, 0),
    "anchor_candidate": (0, 110, 255),
    "uncertain": (255, 200, 0),
    "distractor": (255, 40, 40),
    "context": (150, 150, 150),
}
CELL = (640, 480)
HEADER = 44


def _load_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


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


def _role_color(role: dict) -> tuple[int, int, int]:
    if role["target_score"] >= 0.20:
        return ROLE_COLORS["target_candidate"]
    if role["anchor_score"] >= 0.15:
        return ROLE_COLORS["anchor_candidate"]
    if "context" in role["roles"]:
        return ROLE_COLORS["context"]
    if "distractor" in role["roles"]:
        return ROLE_COLORS["distractor"]
    return ROLE_COLORS["uncertain"]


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


def _line_width(image: Image.Image) -> int:
    return max(4, int(max(image.size) / 300))


def _draw_box(draw, box, color, label, width):
    x1, y1, x2, y2 = [float(v) for v in box]
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    if label:
        draw.text((x1 + 5, y1 + 5), label, fill=color)


def _cell(image: Image.Image, title: str) -> Image.Image:
    canvas = Image.new("RGB", CELL, (15, 15, 15))
    scale = min(CELL[0] / image.width, (CELL[1] - 30) / image.height)
    resized = image.resize(
        (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
        Image.LANCZOS,
    )
    canvas.paste(resized, ((CELL[0] - resized.width) // 2, 30))
    ImageDraw.Draw(canvas).text((6, 7), title[:110], fill=(255, 255, 255))
    return canvas


def _render_conditions(
    image_np: np.ndarray,
    instances: list[dict],
    roles: list[dict],
    masks: dict[int, np.ndarray],
    soft_cfg: dict,
    hard_cfg: dict,
    role_cfg: dict,
    random_seed: int,
) -> dict:
    mask_instances = [
        MaskInstance(item["instance_id"], masks[item["instance_id"]])
        for item in instances
        if item["instance_id"] in masks
    ]
    target_ids = [
        r["instance_id"]
        for r in roles
        if r["target_score"] >= float(role_cfg["target_min_score"])
    ]
    anchor_ids = [
        r["instance_id"]
        for r in roles
        if r["anchor_score"] >= float(role_cfg["anchor_min_score"])
    ]
    weights, protect_ids = weights_from_roles(
        [_role_obj(r) for r in roles],
        target_min=float(role_cfg["target_min_score"]),
        anchor_min=float(role_cfg["anchor_min_score"]),
        distractor_min=float(role_cfg["distractor_min_score"]),
        target_weight=float(soft_cfg["target_weight"]),
        anchor_weight=float(soft_cfg["anchor_weight"]),
        distractor_weight=float(soft_cfg["distractor_high_confidence_weight"]),
        uncertain_weight=float(soft_cfg["uncertain_weight"]),
        context_weight=float(soft_cfg.get("context_weight", 0.7)),
    )
    if not target_ids:
        return {
            "target_only": image_np.copy(),
            "target_anchor": image_np.copy(),
            "rpds_soft": image_np.copy(),
            "target_ids": target_ids,
            "anchor_ids": anchor_ids,
            "c_stats": {},
            "d_stats": {},
            "e_stats": {},
        }
    soft_image, soft_map, e_stats = apply_soft_mask(
        image_np,
        mask_instances,
        weights,
        protect_ids,
        neutral_mode=str(soft_cfg["neutral_fill"]),
        blur_kernel=int(soft_cfg["blur_kernel"]),
    )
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
    # Random control image (for completeness; not shown in the 9-panel sheet).
    total_loss = float((1.0 - soft_map).sum())
    area = int(round(total_loss / (1.0 - float(soft_cfg["distractor_high_confidence_weight"]))))
    random_result = area_matched_random_mask(
        image_np.shape[0], image_np.shape[1], area, seed=random_seed, num_rects=4
    )
    random_weight = np.ones(image_np.shape[:2], dtype=np.float32)
    random_weight[random_result.mask] = float(
        soft_cfg["distractor_high_confidence_weight"]
    )
    neutral = make_neutral(
        image_np, mode=str(soft_cfg["neutral_fill"]), blur_kernel=int(soft_cfg["blur_kernel"])
    )
    random_image = np.clip(
        random_weight[..., None] * image_np.astype(np.float32)
        + (1 - random_weight[..., None]) * neutral.astype(np.float32),
        0,
        255,
    ).astype(np.uint8)
    return {
        "target_only": target_only_image,
        "target_anchor": target_anchor_image,
        "rpds_soft": soft_image,
        "random": random_image,
        "target_ids": target_ids,
        "anchor_ids": anchor_ids,
        "c_stats": c_stats,
        "d_stats": d_stats,
        "e_stats": e_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", default=str(PROJECT_ROOT / "results/experiment_predictions.json")
    )
    parser.add_argument(
        "--analysis", default=str(PROJECT_ROOT / "results/analysis.json")
    )
    parser.add_argument(
        "--instances-dir", default=str(PROJECT_ROOT / "results/instances_eval")
    )
    parser.add_argument("--mask-dir", default=str(PROJECT_ROOT / "cache/masks_eval"))
    parser.add_argument(
        "--metadata", default=str(PROJECT_ROOT / "results/sample_metadata.json")
    )
    parser.add_argument(
        "--suppression-config", default=str(PROJECT_ROOT / "configs/suppression.yaml")
    )
    parser.add_argument(
        "--output-dir", default=str(PROJECT_ROOT / "results/visualizations")
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=[
            "rpds_success_baseline_fail",
            "baseline_success_rpds_fail",
            "both_success",
            "both_fail",
        ],
    )
    args = parser.parse_args()

    payload = json.loads(Path(args.predictions).read_text())
    records = {r["sample_id"]: r for r in payload["samples"] if r["status"] == "ok"}
    analysis = json.loads(Path(args.analysis).read_text())
    metadata = {m["sample_id"]: m for m in json.loads(Path(args.metadata).read_text())}
    sup = _load_yaml(Path(args.suppression_config))
    soft_cfg, hard_cfg = sup["soft"], sup["hard_mask"]
    role_cfg = sup["role_thresholds"]

    selected = {}
    for case in args.cases:
        items = analysis["cases"].get(case, [])
        if items:
            selected[case] = items[0]["sample_id"]
    print("[selected]", json.dumps(selected, indent=2))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for case, sample_id in selected.items():
        record = records[sample_id]
        prepared = json.loads(
            (Path(args.instances_dir) / f"{sample_id}.json").read_text()
        )
        masks = _load_masks(Path(args.mask_dir) / f"{sample_id}.npz")
        image = Image.open(prepared["image_path"]).convert("RGB")
        image_np = np.asarray(image)
        instances = prepared["instances"]
        roles = prepared["roles"]
        role_by_id = {r["instance_id"]: r for r in roles}
        meta = metadata[sample_id]
        random_seed = int(
            record["condition_stats"]["random"].get("seed", 42)
        )
        conditions = _render_conditions(
            image_np,
            instances,
            roles,
            masks,
            soft_cfg,
            hard_cfg,
            role_cfg,
            random_seed,
        )

        width = _line_width(image)
        original = image.copy()
        gt_image = image.copy()
        gt_draw = ImageDraw.Draw(gt_image)
        for idx, region in enumerate(meta["regions"]):
            label = "GT target (report only)" if idx == 0 else "GT anchor (report only)"
            _draw_box(
                gt_draw,
                region["bbox"],
                (255, 255, 255) if idx == 0 else (210, 210, 210),
                label,
                width,
            )
        det_image = image.copy()
        det_draw = ImageDraw.Draw(det_image)
        for item in instances:
            _draw_box(
                det_draw,
                item["bbox"],
                (220, 220, 220),
                f'{item["instance_id"]}:{item["category"]} {item["detection_confidence"]:.2f}',
                max(2, width // 2),
            )
        roles_image = image.copy()
        roles_draw = ImageDraw.Draw(roles_image)
        for item in instances:
            role = role_by_id.get(item["instance_id"])
            if role is None:
                continue
            color = _role_color(role)
            label = (
                f'T{role["target_score"]:.2f} A{role["anchor_score"]:.2f} '
                f'D{role["distractor_score"]:.2f}'
            )
            _draw_box(roles_draw, item["bbox"], color, label, max(2, width // 2))

        c_image = Image.fromarray(conditions["target_only"])
        d_image = Image.fromarray(conditions["target_anchor"])
        e_image = Image.fromarray(conditions["rpds_soft"])
        for img, ids, label_prefix in [
            (c_image, set(conditions["target_ids"]), "keep"),
            (d_image, set(conditions["target_ids"]) | set(conditions["anchor_ids"]), "keep"),
            (e_image, set(conditions["target_ids"]) | set(conditions["anchor_ids"]), "keep"),
        ]:
            draw = ImageDraw.Draw(img)
            for item in instances:
                if item["instance_id"] not in ids:
                    continue
                role = role_by_id.get(item["instance_id"], {})
                color = _role_color(role) if role else (0, 210, 0)
                _draw_box(
                    draw,
                    item["bbox"],
                    color,
                    f'{label_prefix} {item["instance_id"]}',
                    max(2, width // 2),
                )

        baseline_pred = record["predictions"]["original"]
        rpds_pred = record["predictions"]["rpds_soft"]
        baseline_image = image.copy()
        rpds_image = e_image.copy()
        for img, pred, metrics, label in [
            (baseline_image, baseline_pred, record["metrics"]["original"], "baseline"),
            (rpds_image, rpds_pred, record["metrics"]["rpds_soft"], "RPDS"),
        ]:
            draw = ImageDraw.Draw(img)
            if len(pred["boxes_xyxy"]):
                _draw_box(
                    draw,
                    pred["boxes_xyxy"][0],
                    (255, 0, 255),
                    f'{label} top1 IoU {metrics["top1_iou"]:.3f} ({pred["scores"][0]:.3f})',
                    width,
                )

        panels = [
            (original, f"Original | {sample_id}"),
            (gt_image, "GT target/anchor (report only)"),
            (det_image, f"Detected instances: {len(instances)}"),
            (
                roles_image,
                f'Roles: target {len(conditions["target_ids"])}, '
                f'anchor {len(conditions["anchor_ids"])}',
            ),
            (
                c_image,
                f'C Target-only hard mask | supp {conditions["c_stats"].get("suppression_ratio", 0):.1%}',
            ),
            (
                d_image,
                f'D Target+Anchor hard mask | supp {conditions["d_stats"].get("suppression_ratio", 0):.1%}',
            ),
            (
                e_image,
                f'E RPDS soft suppression | supp {conditions["e_stats"].get("suppression_ratio", 0):.1%}',
            ),
            (
                baseline_image,
                f'A Baseline top-1 IoU {record["metrics"]["original"]["top1_iou"]:.3f}',
            ),
            (
                rpds_image,
                f'E RPDS top-1 IoU {record["metrics"]["rpds_soft"]["top1_iou"]:.3f}',
            ),
        ]
        cells = [_cell(img, title) for img, title in panels]
        sheet = Image.new(
            "RGB",
            (CELL[0] * 3, CELL[1] * 3 + HEADER),
            (0, 0, 0),
        )
        header = ImageDraw.Draw(sheet)
        instruction = " ".join(
            textwrap.wrap(record["instruction"], width=150)
        )
        header.text(
            (10, 8),
            f"{case} | {sample_id} | {instruction}",
            fill=(255, 255, 255),
        )
        for index, cell in enumerate(cells):
            sheet.paste(
                cell,
                ((index % 3) * CELL[0], HEADER + (index // 3) * CELL[1]),
            )
        sample_dir = output_dir / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)
        names = [
            "01_original",
            "02_gt_report_only",
            "03_detections",
            "04_roles",
            "05_target_only_mask",
            "06_target_anchor_mask",
            "07_rpds_soft",
            "08_baseline_prediction",
            "09_rpds_prediction",
        ]
        for name, (img, _) in zip(names, panels):
            img.save(sample_dir / f"{name}.jpg", quality=90)
        sheet_path = output_dir / f"{case}_{sample_id}.jpg"
        sheet.save(sheet_path, quality=90)
        print(f"[written] {sheet_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
