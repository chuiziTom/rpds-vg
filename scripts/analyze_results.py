#!/usr/bin/env python3
"""Paired analysis for H1/H2/H3 and case selection for visualization."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ["original", "random", "target_only", "target_anchor", "rpds_soft"]


def bootstrap_ci(values: np.ndarray, seed: int = 42, n: int = 2000) -> dict:
    if values.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    means = np.array(
        [rng.choice(values, size=values.size, replace=True).mean() for _ in range(n)]
    )
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
    }


def sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def paired(rows: list[dict], left: str, right: str, seed: int = 42) -> dict:
    d_iou = np.array(
        [
            r["metrics"][left]["top1_iou"] - r["metrics"][right]["top1_iou"]
            for r in rows
        ]
    )
    d_top1 = np.array(
        [
            float(r["metrics"][left]["top1_acc"])
            - float(r["metrics"][right]["top1_acc"])
            for r in rows
        ]
    )
    wins = int((d_iou > 1e-9).sum())
    losses = int((d_iou < -1e-9).sum())
    return {
        "left": left,
        "right": right,
        "n": len(rows),
        "delta_iou": bootstrap_ci(d_iou, seed),
        "delta_top1": bootstrap_ci(d_top1, seed),
        "wins": wins,
        "losses": losses,
        "ties": len(rows) - wins - losses,
        "sign_test_p_iou": sign_test_p(wins, losses),
    }


def summarize_group(rows: list[dict]) -> dict:
    return {
        condition: {
            "n": len(rows),
            "top1_acc": float(
                np.mean([r["metrics"][condition]["top1_acc"] for r in rows])
            ),
            "top5_acc": float(
                np.mean([r["metrics"][condition]["topk_acc"] for r in rows])
            ),
            "mean_iou": float(
                np.mean([r["metrics"][condition]["top1_iou"] for r in rows])
            ),
            "mean_suppression_ratio": float(
                np.mean(
                    [r["condition_stats"][condition].get("suppression_ratio", 0.0) for r in rows]
                )
            ),
        }
        for condition in CONDITIONS
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", default=str(PROJECT_ROOT / "results/experiment_predictions.json")
    )
    parser.add_argument("--output", default=str(PROJECT_ROOT / "results/analysis.json"))
    args = parser.parse_args()

    payload = json.loads(Path(args.predictions).read_text())
    rows = [r for r in payload["samples"] if r["status"] == "ok"]
    analysis: dict = {"n": len(rows), "overall": summarize_group(rows), "pairs": {}}

    pairs = [
        ("random", "original"),
        ("target_only", "original"),
        ("target_anchor", "original"),
        ("rpds_soft", "original"),
        ("target_anchor", "target_only"),
        ("target_anchor", "random"),
        ("rpds_soft", "random"),
        ("rpds_soft", "target_only"),
        ("rpds_soft", "target_anchor"),
    ]
    for left, right in pairs:
        analysis["pairs"][f"{left}_vs_{right}"] = paired(rows, left, right)

    # Subgroups.
    subgroups: dict[str, list[dict]] = defaultdict(list)
    for record in rows:
        subgroups[f"stratum:{record.get('stratum')}"].append(record)
        n_targets = record.get("num_target_candidates", 0)
        if n_targets == 0:
            subgroups["target_candidates:0"].append(record)
        elif n_targets <= 2:
            subgroups["target_candidates:1-2"].append(record)
        elif n_targets <= 5:
            subgroups["target_candidates:3-5"].append(record)
        else:
            subgroups["target_candidates:>5"].append(record)
        area = record.get("target_relative_area") or 0.0
        if area < 0.00055:
            subgroups["target_area:small"].append(record)
        elif area < 0.005:
            subgroups["target_area:medium"].append(record)
        else:
            subgroups["target_area:large"].append(record)
        subgroups[f"parser:{record.get('parser')}"].append(record)
        if record.get("skipped_suppression"):
            subgroups["suppression:skipped"].append(record)
    analysis["subgroups"] = {
        key: summarize_group(group)
        for key, group in subgroups.items()
        if len(group) >= 5
    }

    # Candidate recall and suppression coverage.
    target_recall = np.array(
        [r.get("target_candidate_recall_iou") or 0.0 for r in rows]
    )
    def _anchor_recall_value(record):
        # Prefer the v2 metric that matches every auxiliary GT region.
        if record.get("anchor_candidate_recall_v2") is not None:
            return record["anchor_candidate_recall_v2"]
        return record.get("anchor_candidate_recall_iou")

    anchor_recall = np.array(
        [
            value
            for value in (_anchor_recall_value(record) for record in rows)
            if value is not None
        ]
    )
    analysis["candidates"] = {
        "target_candidate_recall_at_0.5": float((target_recall > 0.5).mean()),
        "target_candidate_recall_mean_iou": float(target_recall.mean()),
        "anchor_candidate_recall_at_0.5": float((anchor_recall > 0.5).mean())
        if anchor_recall.size
        else None,
        "anchor_candidate_recall_mean_iou": float(anchor_recall.mean())
        if anchor_recall.size
        else None,
        "num_anchor_gt_samples": int(anchor_recall.size),
        "num_skipped_suppression": int(
            sum(bool(r.get("skipped_suppression")) for r in rows)
        ),
        "mean_num_target_candidates": float(
            np.mean([r["num_target_candidates"] for r in rows])
        ),
        "mean_num_anchor_candidates": float(
            np.mean([r["num_anchor_candidates"] for r in rows])
        ),
    }

    # Correlation between suppression ratio and delta IoU.
    correlations = {}
    for condition in ["target_only", "target_anchor", "rpds_soft"]:
        ratios = np.array(
            [
                r["condition_stats"][condition].get("suppression_ratio", 0.0)
                for r in rows
            ]
        )
        deltas = np.array(
            [
                r["metrics"][condition]["top1_iou"]
                - r["metrics"]["original"]["top1_iou"]
                for r in rows
            ]
        )
        if ratios.std() > 1e-9 and deltas.std() > 1e-9:
            correlations[condition] = {
                "pearson": float(np.corrcoef(ratios, deltas)[0, 1]),
                "spearman": float(
                    np.corrcoef(
                        np.argsort(np.argsort(ratios)),
                        np.argsort(np.argsort(deltas)),
                    )[0, 1]
                ),
            }
    analysis["suppression_correlation"] = correlations

    # Case selection (evaluation-only).
    def iou(record, condition):
        return record["metrics"][condition]["top1_iou"]

    cases = {
        "rpds_success_baseline_fail": [
            r for r in rows if iou(r, "rpds_soft") >= 0.5 and iou(r, "original") < 0.5
        ],
        "baseline_success_rpds_fail": [
            r for r in rows if iou(r, "original") >= 0.5 and iou(r, "rpds_soft") < 0.5
        ],
        "both_success": [
            r for r in rows if iou(r, "original") >= 0.5 and iou(r, "rpds_soft") >= 0.5
        ],
        "both_fail": [
            r for r in rows if iou(r, "original") < 0.5 and iou(r, "rpds_soft") < 0.5
        ],
    }
    analysis["cases"] = {
        name: [
            {
                "sample_id": r["sample_id"],
                "stratum": r.get("stratum"),
                "instruction": r["instruction"],
                "original_iou": iou(r, "original"),
                "rpds_iou": iou(r, "rpds_soft"),
                "target_anchor_iou": iou(r, "target_anchor"),
                "random_iou": iou(r, "random"),
                "num_target_candidates": r["num_target_candidates"],
                "suppression_ratio": r["condition_stats"]["rpds_soft"].get(
                    "suppression_ratio", 0.0
                ),
            }
            for r in sorted(
                records,
                key=lambda x: abs(iou(x, "rpds_soft") - iou(x, "original")),
                reverse=True,
            )[:5]
        ]
        for name, records in cases.items()
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(analysis, indent=2, ensure_ascii=False))

    print(json.dumps(analysis["overall"], indent=2, ensure_ascii=False))
    print("=== pairs")
    for name, result in analysis["pairs"].items():
        print(
            f"{name:32s} dIoU={result['delta_iou']['mean']:+.4f} "
            f"CI[{result['delta_iou']['ci_low']:+.4f},{result['delta_iou']['ci_high']:+.4f}] "
            f"W/L/T={result['wins']}/{result['losses']}/{result['ties']} "
            f"p={result['sign_test_p_iou']:.4f}"
        )
    print("=== candidates")
    print(json.dumps(analysis["candidates"], indent=2))
    print("=== cases")
    for name, items in analysis["cases"].items():
        print(name, len(items), [x["sample_id"] for x in items[:3]])
    print(f"[written] {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
