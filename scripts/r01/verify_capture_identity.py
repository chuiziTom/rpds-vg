"""R0.1 instrumentation gate (task book 11.1).

With Attention Capture enabled but no reallocation, the model output must be
identical to the uninstrumented model:

    max|logits_new - logits_old| < 1e-6
    max|boxes_new  - boxes_old | < 1e-6

Note on ``pred_logits``: AerialVG's ``ContrastiveEmbed`` fills every *padded*
text position with ``-inf`` (verified: ~237 of 256 columns).  ``inf - inf`` is
NaN, so the comparison is done twice — on the finite support of the raw logits
and on the sigmoid probabilities (which map ``-inf`` to exactly 0.0).  Both
must be below the tolerance.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import load_config, read_jsonl, resolve, write_json
from rpds.attention.capture import AttentionInstrumentation


def compare(base: dict, new: dict) -> dict:
    a, b = base["logits"], new["logits"]
    finite = torch.isfinite(a) & torch.isfinite(b)
    d_finite = float((a[finite] - b[finite]).abs().max()) if finite.any() else 0.0
    pa, pb = torch.sigmoid(a), torch.sigmoid(b)
    d_prob = float((pa - pb).abs().max())
    d_box = float((base["boxes"] - new["boxes"]).abs().max())
    same_mask = bool(torch.equal(torch.isfinite(a), torch.isfinite(b)))
    return {"max_dlogits_finite": d_finite, "max_dlogits_sigmoid": d_prob,
            "max_dboxes": d_box, "same_inf_mask": same_mask}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", default="results/r01_attention/capture_identity.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    from rpds.model_runner import AerialVGRunner

    runner = AerialVGRunner(cfg)
    image_dir = resolve(cfg["paths"]["image_dir"])
    rows = read_jsonl(resolve(cfg["paths"]["results_dir"]) / "manifests" / "val.jsonl")[: args.n]

    results = []
    worst = {"logits": 0.0, "boxes": 0.0}
    for r in rows:
        path = os.path.join(image_dir, r["filename"])
        base = runner.infer(path, r["caption"], instrumentation=None)

        captured = {"n": 0}

        def cb(probs, probe):
            captured["n"] += 1
            return None

        inst = AttentionInstrumentation(runner.model, cb)
        with inst:
            new = runner.infer(path, r["caption"], instrumentation=None)

        d = compare(base, new)
        worst["logits"] = max(worst["logits"], d["max_dlogits_finite"], d["max_dlogits_sigmoid"])
        worst["boxes"] = max(worst["boxes"], d["max_dboxes"])
        d.update(sample_key=r["sample_key"], hca_calls=captured["n"])
        results.append(d)
        print(f"{r['sample_key']}: dlogits_fin={d['max_dlogits_finite']:.3e} "
              f"dprob={d['max_dlogits_sigmoid']:.3e} dboxes={d['max_dboxes']:.3e} "
              f"same_inf_mask={d['same_inf_mask']} calls={captured['n']}")

    ok = worst["logits"] < args.tol and worst["boxes"] < args.tol
    summary = {"n_samples": len(results), "tolerance": args.tol, "worst": worst,
               "all_inf_masks_equal": all(r["same_inf_mask"] for r in results),
               "passed": bool(ok), "per_sample": results}
    write_json(resolve(args.out), summary)
    print(json.dumps({"worst": worst, "passed": ok}, indent=1))
    if not ok:
        print("FAILED: capture-only inference is not identical to the baseline", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
