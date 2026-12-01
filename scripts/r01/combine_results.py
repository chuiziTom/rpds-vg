"""Combine the per-split artefacts into the single files the report references."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import load_config, read_csv, read_json, resolve, write_csv, write_json


def main():
    cfg = load_config()
    out = resolve(cfg["paths"]["results_dir"])
    parts = {}
    for split in ("val", "test"):
        p = out / f"summary_{split}.json"
        if p.exists():
            parts[split] = read_json(p)

    combined = {"experiment": "R0.1 role-aware relation-preserving attention reallocation",
                "splits": parts}
    write_json(out / "summary.json", combined)

    for name in ("paired_metrics", "per_sample_metrics", "stratified_metrics"):
        rows = []
        for split in ("val", "test"):
            p = out / f"{name}_{split}.csv"
            if p.exists():
                rows += read_csv(p)
        if rows:
            write_csv(out / f"{name}.csv", rows)
    print("wrote summary.json, paired_metrics.csv, per_sample_metrics.csv, stratified_metrics.csv")


if __name__ == "__main__":
    main()
