#!/usr/bin/env python3
"""Run the frozen official AerialVG baseline.

Modes
-----
--smoke      Single official demo image (no dataset required).
--manifest   Batch inference over a CSV manifest with columns
             ``sample_id,image_path,instruction,split``.

Ground truth is never passed to the model. In batch mode, if ``--annotations``
is supplied, evaluation happens *after* every prediction has been written.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rpds.evaluation.metrics import normalize_xyxy_pixels, topk_metrics  # noqa: E402
from rpds.grounding.aerialvg_adapter import AerialVGAdapter  # noqa: E402

DEFAULT_REPO = PROJECT_ROOT / "third_party" / "AerialVG"
DEFAULT_CKPT = PROJECT_ROOT / "checkpoints" / "aerialvg.pth"
DEFAULT_IMAGE = DEFAULT_REPO / "images" / "demo.JPG"
DEFAULT_INSTRUCTION = "A blue car is parking on the right road with a white sedan above it."


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_commit(repo: Path) -> str | None:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return None


def _config_snapshot(repo: Path, checkpoint: Path, adapter: AerialVGAdapter) -> dict:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            name: _version(name)
            for name in ["torch", "torchvision", "transformers", "timm", "numpy"]
        },
        "aerialvg_repo": str(repo),
        "aerialvg_commit": _git_commit(repo),
        "checkpoint": str(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "bert_model": adapter.bert_model,
        "load_result": adapter.load_result,
        "device": str(adapter.device),
        "short_side": adapter.short_side,
        "max_size": adapter.max_size,
    }


def _draw(pil: Image.Image, prediction, topk: int = 5) -> Image.Image:
    out = pil.copy()
    draw = ImageDraw.Draw(out)
    colors = ["#00ff00", "#00aaff", "#ffaa00", "#ff00aa", "#aa00ff"]
    for rank, (box, score) in enumerate(
        zip(prediction.boxes_xyxy[:topk], prediction.scores[:topk])
    ):
        x1, y1, x2, y2 = box.tolist()
        color = colors[rank % len(colors)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=max(3, out.width // 500))
        draw.text((x1 + 4, y1 + 4), f"#{rank} {score:.3f}", fill=color)
    return out


def _load_gt_first_box(annotations: Path) -> dict[tuple[str, str], np.ndarray]:
    """Read the first region keyed by (filename, caption).

    The official ``Normalize`` transform converts absolute-pixel xyxy boxes to
    normalized cxcywh, and ``eval.py`` uses ``boxes[0]`` as the target. A single
    image can carry several annotations, so filename alone is not a safe key;
    the caption disambiguates them.
    """
    mapping: dict[tuple[str, str], np.ndarray] = {}
    duplicates = 0
    with annotations.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            regions = record.get("grounding", {}).get("regions", [])
            if regions:
                key = (record["filename"], record["grounding"].get("caption", ""))
                if key in mapping:
                    duplicates += 1
                mapping[key] = normalize_xyxy_pixels(
                    regions[0]["bbox"], record["width"], record["height"]
                )
    if duplicates:
        print(f"[warn] {duplicates} duplicate (filename, caption) annotation keys")
    return mapping


def _load_gt_metadata(path: Path) -> dict[str, np.ndarray]:
    """Load evaluation-only GT keyed by sample_id (no filename ambiguity)."""
    payload = json.loads(path.read_text())
    return {
        item["sample_id"]: np.asarray(
            item["target_bbox_cxcywh_norm"], dtype=np.float32
        )
        for item in payload
    }


def run_smoke(args: argparse.Namespace) -> dict:
    image_path = Path(args.image)
    pil = Image.open(image_path).convert("RGB")
    adapter = AerialVGAdapter(
        repo=args.repo,
        checkpoint=args.checkpoint,
        bert_model=args.bert,
        device=args.device,
        short_side=args.short_side,
        max_size=args.max_size,
        strict=True,
        terminal_punctuation_workaround=args.terminal_punctuation_workaround,
    )
    prediction = adapter.predict(
        pil,
        args.instruction,
        sample_id="demo",
        topk=args.topk,
        measure_memory=True,
    )
    result = {
        "mode": "smoke",
        "image": str(image_path),
        "instruction": args.instruction,
        "prediction": prediction.to_json(),
        "config": _config_snapshot(Path(args.repo), Path(args.checkpoint), adapter),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    vis = PROJECT_ROOT / "results" / "visualizations" / "baseline_smoke.jpg"
    vis.parent.mkdir(parents=True, exist_ok=True)
    _draw(pil, prediction, args.topk).save(vis)
    print(json.dumps(result["prediction"], indent=2, ensure_ascii=False))
    print(f"[written] {output}")
    print(f"[visual]  {vis}")
    return result


def run_manifest(args: argparse.Namespace) -> dict:
    manifest = Path(args.manifest)
    if not manifest.exists():
        raise FileNotFoundError(f"manifest not found: {manifest}")
    rows = list(csv.DictReader(manifest.open()))
    required = {"sample_id", "image_path", "instruction"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"manifest must contain columns {sorted(required)}")

    adapter = AerialVGAdapter(
        repo=args.repo,
        checkpoint=args.checkpoint,
        bert_model=args.bert,
        device=args.device,
        short_side=args.short_side,
        max_size=args.max_size,
        strict=True,
        terminal_punctuation_workaround=args.terminal_punctuation_workaround,
    )

    records = []
    started_all = time.perf_counter()
    for index, row in enumerate(rows, start=1):
        image_path = Path(row["image_path"])
        record = {
            "sample_id": row["sample_id"],
            "image_path": str(image_path),
            "instruction": row["instruction"],
            "split": row.get("split"),
            "status": "ok",
            "error": None,
        }
        try:
            pil = Image.open(image_path).convert("RGB")
            prediction = adapter.predict(
                pil,
                row["instruction"],
                sample_id=row["sample_id"],
                topk=args.topk,
                measure_memory=args.measure_memory,
            )
            record["prediction"] = prediction.to_json()
        except Exception as exc:  # noqa: BLE001 - recorded, never silent
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
        records.append(record)
        print(
            f"[{index}/{len(rows)}] {row['sample_id']}: {record['status']}"
            + (f" ({record['error']})" if record["error"] else ""),
            flush=True,
        )

    result = {
        "mode": "manifest",
        "manifest": str(manifest),
        "num_samples": len(rows),
        "num_ok": sum(r["status"] == "ok" for r in records),
        "num_error": sum(r["status"] == "error" for r in records),
        "wall_seconds": round(time.perf_counter() - started_all, 2),
        "config": _config_snapshot(Path(args.repo), Path(args.checkpoint), adapter),
        "predictions": records,
    }

    if args.metadata or args.annotations:
        if args.metadata:
            gt_map = _load_gt_metadata(Path(args.metadata))
            lookup = lambda rec: gt_map.get(rec["sample_id"])  # noqa: E731
        else:
            gt_map = _load_gt_first_box(Path(args.annotations))
            lookup = lambda rec: gt_map.get(  # noqa: E731
                (Path(rec["image_path"]).name, rec["instruction"])
            )
        evaluated = []
        for record in records:
            if record["status"] != "ok":
                continue
            gt = lookup(record)
            if gt is None:
                record["evaluation"] = {"status": "missing_gt"}
                continue
            metrics = topk_metrics(
                np.asarray(record["prediction"]["boxes_cxcywh_norm"]),
                gt,
                topk=args.topk,
                iou_threshold=args.iou_threshold,
            )
            record["evaluation"] = metrics.__dict__
            evaluated.append(record)
        if evaluated:
            latencies = [
                r["prediction"]["latency_ms"]
                for r in evaluated
                if "prediction" in r and r["prediction"].get("latency_ms") is not None
            ]
            peaks = [
                r["prediction"]["peak_gpu_mb"]
                for r in evaluated
                if "prediction" in r and r["prediction"].get("peak_gpu_mb") is not None
            ]
            result["summary"] = {
                "num_evaluated": len(evaluated),
                "top1_acc": float(np.mean([r["evaluation"]["top1_acc"] for r in evaluated])),
                "topk_acc": float(np.mean([r["evaluation"]["topk_acc"] for r in evaluated])),
                "mean_iou": float(np.mean([r["evaluation"]["top1_iou"] for r in evaluated])),
                "latency_ms_mean": float(np.mean(latencies)) if latencies else None,
                "latency_ms_p50": float(np.median(latencies)) if latencies else None,
                "peak_gpu_mb_max": float(np.max(peaks)) if peaks else None,
            }
        result["num_missing_gt"] = sum(
            r.get("evaluation", {}).get("status") == "missing_gt" for r in records
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[written] {output}")
    if "summary" in result:
        print(json.dumps(result["summary"], indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--manifest", type=str)
    parser.add_argument("--annotations", type=str, default=None)
    parser.add_argument(
        "--metadata",
        type=str,
        default=None,
        help="Evaluation-only sample metadata with GT keyed by sample_id.",
    )
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--repo", default=str(DEFAULT_REPO))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    parser.add_argument("--bert", default="bert-base-uncased")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--short-side", type=int, default=800)
    parser.add_argument("--max-size", type=int, default=1333)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--measure-memory", action="store_true")
    parser.add_argument(
        "--terminal-punctuation-workaround",
        action="store_true",
        help="Append a period only when the caption lacks '.'/'?'; required for "
        "upstream bertwarper on truncated captions. Recorded per sample.",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.smoke:
        args.output = args.output or str(PROJECT_ROOT / "results" / "baseline_smoke.json")
        run_smoke(args)
        return 0
    if args.manifest:
        args.output = args.output or str(PROJECT_ROOT / "results" / "baseline_predictions.json")
        run_manifest(args)
        return 0
    parser.error("choose --smoke or --manifest")


if __name__ == "__main__":
    raise SystemExit(main())
