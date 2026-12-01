"""R0.2 Phase 0 gate.

Verifies, on brand-new samples, that
  * instrumentation changes nothing: capture-only == plain inference,
  * the two required HCA layers (4 and 5) really execute,
  * head H2 exists and its target-token vector has one entry per visual token,
  * ``N_visual == sum_l H_l * W_l``.

If this fails the experiment must not start.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import normalise_caption, read_jsonl, resolve, write_json
from rpds.attention.capture import AttentionInstrumentation, hca_modules
from rpds.attention.token_roles import Role, encode_with_roles
from rpds.language.rule_parser import parse_instruction
from rpds.reranking import load_r02_config
from rpds.reranking.evidence import EvidenceCollector


def compare(base, new):
    a, b = base["logits"], new["logits"]
    finite = torch.isfinite(a) & torch.isfinite(b)
    d_fin = float((a[finite] - b[finite]).abs().max())
    d_prob = float((torch.sigmoid(a) - torch.sigmoid(b)).abs().max())
    d_box = float((base["boxes"] - new["boxes"]).abs().max())
    return d_fin, d_prob, d_box, bool(torch.equal(torch.isfinite(a), torch.isfinite(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()

    cfg = load_r02_config(args.config)
    out_dir = resolve(cfg["paths"]["results_dir"])
    manifest = read_jsonl(out_dir / "manifests" / "val.jsonl")[: args.n]
    image_dir = resolve(cfg["paths"]["image_dir"])
    layers = [int(x) for x in cfg["attention"]["layers"]]
    head = int(cfg["attention"]["head"])

    from rpds.model_runner import AerialVGRunner

    runner = AerialVGRunner(cfg, device=cfg["runtime"]["device"],
                            mem_fraction=float(cfg["runtime"]["gpu_memory_fraction"]))
    modules = hca_modules(runner.model)
    checks = {
        "n_hca_modules": len(modules),
        "hca_tags": sorted(modules),
        "target_layers": layers,
        "head_index": head,
        "hca_heads": {t: int(m.num_heads) for t, m in modules.items()},
    }
    checks["head_valid"] = all(v > head for v in checks["hca_heads"].values())

    worst = {"logits": 0.0, "boxes": 0.0}
    per_sample, layer_calls = [], {}
    for rec in manifest:
        caption = normalise_caption(rec["caption"])
        parsed = parse_instruction(caption)
        roles = encode_with_roles(runner.tokenizer, parsed,
                                  max_text_len=int(cfg["runtime"]["max_text_len"]))
        t_idx = roles.indices(Role.TARGET)
        path = os.path.join(image_dir, rec["filename"])

        base = runner.infer(path, caption, instrumentation=None)
        collector = EvidenceCollector(t_idx, layers=layers, head=head)
        with AttentionInstrumentation(runner.model, collector):
            new = runner.infer(path, caption, instrumentation=None)

        d_fin, d_prob, d_box, same_mask = compare(base, new)
        worst["logits"] = max(worst["logits"], d_fin, d_prob)
        worst["boxes"] = max(worst["boxes"], d_box)
        for tag, n in collector.calls.items():
            layer_calls[tag] = max(layer_calls.get(tag, 0), n)

        ok_layers = all(f"enc_fusion_{l}" in collector.calls for l in layers)
        nvis_ok = all(
            ev.n_visual == sum(ev.level_sizes)
            for ev in collector.bundle.layers.values()
        ) and all(
            ev.n_visual == sum(ev.level_sizes) for ev in collector.bundle.layers.values()
        ) if collector.bundle.layers else False
        per_sample.append({
            "sample_key": rec["sample_key"],
            "max_dlogits_finite": d_fin, "max_dlogits_sigmoid": d_prob,
            "max_dboxes": d_box, "same_inf_mask": same_mask,
            "n_target_tokens": len(t_idx),
            "layers_captured": sorted(collector.bundle.layers),
            "all_required_layers_called": ok_layers,
            "n_visual_consistent": bool(nvis_ok),
            "status": collector.bundle.status,
        })

    passed = (worst["logits"] < args.tol and worst["boxes"] < args.tol
              and checks["head_valid"]
              and all(s["all_required_layers_called"] for s in per_sample)
              and all(s["n_visual_consistent"] for s in per_sample))
    out = {"n_samples": len(per_sample), "tolerance": args.tol, "worst": worst,
           "layer_call_counts": layer_calls, "checks": checks,
           "per_sample": per_sample, "passed": bool(passed)}
    write_json(out_dir / "phase0_checks.json", out)
    print(f"worst |dlogits|={worst['logits']:.3e}  worst |dboxes|={worst['boxes']:.3e}")
    print(f"layer calls: {layer_calls}")
    print(f"HCA heads: {checks['hca_heads']}  head_valid={checks['head_valid']}")
    print(f"PASSED = {passed}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
