"""R0.2 Phase 1/2 inference: one forward pass per sample, GT-free.

For each sample it writes

  * the model's own Top-5 candidates (boxes in normalised cxcywh, scores),
  * the H2 target-token attention vectors of HCA layers 4 and 5,
  * the multi-scale ``spatial_shapes``,
  * timing and memory.

No annotation file is opened here.  Ground truth is joined only in
``analyze_r02.py``.

Usage
-----
    python scripts/r02/run_r02_inference.py --split val
    python scripts/r02/run_r02_inference.py --split test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import normalise_caption, read_jsonl, resolve, set_seed, write_json
from rpds.attention.capture import AttentionInstrumentation
from rpds.attention.token_roles import Role, encode_with_roles
from rpds.evaluation.selection import assert_no_gt, select_topk
from rpds.language.rule_parser import parse_instruction
from rpds.reranking import load_r02_config
from rpds.reranking.evidence import EvidenceCollector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-tag", default="")
    args = ap.parse_args()

    cfg = load_r02_config(args.config)
    set_seed(int(cfg["seed"]))
    out_dir = resolve(cfg["paths"]["results_dir"])
    manifest_path = out_dir / "manifests" / f"{args.split}.jsonl"
    manifest = read_jsonl(manifest_path)
    if args.limit:
        manifest = manifest[: args.limit]
    image_dir = resolve(cfg["paths"]["image_dir"])

    layers = [int(x) for x in cfg["attention"]["layers"]]
    head = int(cfg["attention"]["head"])
    k = int(cfg["method"]["k"])

    from rpds.model_runner import AerialVGRunner

    runner = AerialVGRunner(cfg, device=cfg["runtime"]["device"],
                            mem_fraction=float(cfg["runtime"]["gpu_memory_fraction"]))
    print(f"[r02] device={runner.device} layers={layers} head={head} k={k}")

    # latency warm-up (discarded)
    if manifest:
        for _ in range(2):
            runner.infer(os.path.join(image_dir, manifest[0]["filename"]),
                         normalise_caption(manifest[0]["caption"]), instrumentation=None)
        if runner.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(runner.device)

    pred_path = out_dir / f"predictions_{args.split}{args.out_tag}.jsonl"
    npz_path = out_dir / f"evidence_{args.split}{args.out_tag}.npz"
    rows, evidence = [], {}
    t_start = time.time()

    for i, rec in enumerate(manifest):
        assert_no_gt(rec)
        caption = normalise_caption(rec["caption"])
        parsed = parse_instruction(caption)
        roles = encode_with_roles(runner.tokenizer, parsed,
                                  max_text_len=int(cfg["runtime"]["max_text_len"]))
        target_idx = roles.indices(Role.TARGET)

        collector = EvidenceCollector(target_idx, layers=layers, head=head)
        inst = AttentionInstrumentation(runner.model, collector)
        out = runner.infer(os.path.join(image_dir, rec["filename"]), caption,
                           instrumentation=inst)

        scores, boxes = out["scores"], out["boxes"]          # [900], [900,4] cxcywh norm
        top_scores, top_boxes = select_topk(scores, boxes, k)

        shapes = None
        mask = None
        for l in layers:
            ev = collector.bundle.get(l)
            if ev is not None:
                evidence[f"{rec['sample_key']}|L{l}"] = ev.vector
                shapes = ev.spatial_shapes
                mask = ev.mask_v
        attention_ok = bool(collector.bundle.ok) and shapes is not None

        rows.append({
            "sample_key": rec["sample_key"],
            "split": args.split,
            "filename": rec["filename"],
            "caption": rec["caption"],
            "parser_status": parsed.parse_status,
            "n_target_tokens": len(target_idx),
            "attention_ok": attention_ok,
            "attention_status": collector.bundle.status,
            "n_candidates": int(len(top_boxes)),
            "spatial_shapes": shapes,
            "has_padding": mask is not None,
            "top5_boxes": [[round(float(v), 8) for v in b] for b in top_boxes.tolist()],
            "top5_scores": [round(float(v), 8) for v in top_scores.tolist()],
            "latency_ms": float(out["latency_ms"]),
            "input_hw": list(out["input_hw"]),
            "hca_calls": dict(collector.calls),
        })
        if (i + 1) % 20 == 0:
            print(f"[r02] {i+1}/{len(manifest)} ({time.time()-t_start:.0f}s)", flush=True)

    with open(pred_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(npz_path, **evidence)

    # enrich the manifest with the realised attention/candidate status
    by_key = {r["sample_key"]: r for r in rows}
    enriched = []
    for rec in manifest:
        r = by_key.get(rec["sample_key"])
        if r is None:
            enriched.append(rec)
            continue
        enriched.append({**rec,
                         "attention_ok": r["attention_ok"],
                         "n_candidates": r["n_candidates"]})
    with open(manifest_path, "w", encoding="utf-8") as f:
        for m in enriched:
            f.write(json.dumps(m) + "\n")

    peak = runner.peak_memory_mb()
    write_json(out_dir / f"run_{args.split}{args.out_tag}.json", {
        "split": args.split, "n_samples": len(manifest), "seconds": time.time() - t_start,
        "peak_gpu_mb": peak, "device": str(runner.device),
        "layers": layers, "head": head, "k": k,
        "attention_ok": sum(1 for r in rows if r["attention_ok"]),
        "msdeformattn_native_op": runner.op_is_native,
        "mean_latency_ms": float(np.mean([r["latency_ms"] for r in rows])),
    })
    print(f"[r02] done: {len(rows)} samples, attention_ok={sum(1 for r in rows if r['attention_ok'])}, "
          f"peak={peak:.0f}MB, {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
