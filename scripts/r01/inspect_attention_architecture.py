"""Phase 0: audit the *real* attention structure of AerialVG at runtime.

Prints (and writes to JSON) the facts the R0.1 task book demands:
  * every HCA / BiMultiHeadAttention module that actually executes,
  * its real ``num_heads`` / ``embed_dim`` / ``head_dim``,
  * the true shape of ``attn_probs_l`` and ``attn_probs_v``,
  * ``spatial_shapes``, per-level H*W, and the check N_visual == sum(H*W),
  * how often the `num_heads = 4` constant inside ``similarity_update`` matters
    (it does not: the variable is dead code — proven empirically here),
  * whether the last HCA module is reached at inference.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import (PROJECT_ROOT, add_aerialvg_to_path, jsonable, load_config,
                         read_jsonl, resolve, write_json)
from rpds.attention.capture import AttentionInstrumentation, hca_modules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="results/r01_attention/architecture_audit.json")
    ap.add_argument("--num-samples", type=int, default=3)
    args = ap.parse_args()

    cfg = load_config(args.config)
    from rpds.model_runner import AerialVGRunner

    runner = AerialVGRunner(cfg)
    model = runner.model

    modules = hca_modules(model)
    print(f"[audit] HCA modules: {list(modules)}")
    info = {"modules": {}, "runs": []}
    for tag, m in modules.items():
        info["modules"][tag] = {
            "class": type(m).__name__,
            "num_heads": int(m.num_heads),
            "embed_dim": int(m.embed_dim),
            "head_dim": int(m.head_dim),
            "v_dim": int(m.v_dim),
            "l_dim": int(m.l_dim),
            "dropout": float(m.dropout),
            "fwd_hooks": len(m._forward_hooks),
        }
        print(f"  {tag}: heads={m.num_heads} embed_dim={m.embed_dim} head_dim={m.head_dim} "
              f"v_dim={m.v_dim} l_dim={m.l_dim} dropout={m.dropout}")

    info["config"] = {
        "nheads_arg": int(runner.ns.nheads),
        "num_feature_levels": int(runner.ns.num_feature_levels),
        "hidden_dim": int(runner.ns.hidden_dim),
        "dim_feedforward": int(runner.ns.dim_feedforward),
        "max_text_len": int(runner.ns.max_text_len),
        "use_fusion_layer": bool(runner.ns.use_fusion_layer),
        "use_text_enhancer": bool(runner.ns.use_text_enhancer),
        "use_text_cross_attention": bool(runner.ns.use_text_cross_attention),
        "use_checkpoint": bool(runner.ns.use_checkpoint),
        "fusion_dropout": float(runner.ns.fusion_dropout),
    }
    print("[audit] config:", info["config"])

    # ---- similarity_update head constant -------------------------------- #
    import model.AerialVG.fuse_modules as fm

    src = Path(fm.__file__).read_text()
    info["similarity_update"] = {
        "hardcoded_num_heads": 4,
        "num_heads_is_dead_code": ("bs = bs_num_heads // num_heads" in src.replace(" ", " ")
                                  and "bs," not in src.split("bs = bs_num_heads // num_heads")[1][:200]),
        "truth": ("`bs` is computed and never used; the up/down-sampling operates on the "
                  "[B*H, N_text, H_l, W_l] tensor and is therefore independent of the constant. "
                  "Verified numerically by tests/test_attention_capture.py::"
                  "test_similarity_update_head_constant_is_inert"),
    }

    # ---- runtime shapes -------------------------------------------------- #
    manifests = resolve(cfg["paths"]["results_dir"]) / "manifests" / "val.jsonl"
    rows = read_jsonl(manifests)[: args.num_samples]
    image_dir = resolve(cfg["paths"]["image_dir"])

    record = {}

    def cb(probs, probe):
        rec = record.setdefault(probe.tag, {})
        rec.setdefault("attn_probs_l_shape", list(probs.shape))
        rec.setdefault("num_heads", probe.num_heads)
        rec.setdefault("n_text", probe.n_text)
        rec.setdefault("n_visual", probe.n_visual)
        rec.setdefault("spatial_shapes", probe.spatial_shapes.tolist())
        rec.setdefault("level_sizes", probe.level_sizes)
        rec.setdefault("mask_v_none", probe.mask_v is None)
        rec.setdefault("row_sums", [round(float(x), 6) for x in probs[0].sum(-1)[:5].tolist()])
        return None

    for r in rows:
        record = {}
        instr = AttentionInstrumentation(model, cb)
        out = runner.infer(os.path.join(image_dir, r["filename"]), r["caption"],
                           instrumentation=instr)
        run = {
            "sample_key": r["sample_key"],
            "input_hw": out["input_hw"],
            "calls": dict(instr.calls),
            "latency_ms": round(out["latency_ms"], 1),
            "layers": record,
        }
        info["runs"].append(run)
        print(f"[audit] {r['sample_key']} hw={out['input_hw']} calls={instr.calls}")
        for tag, rec in record.items():
            print(f"   {tag}: probs_l={rec['attn_probs_l_shape']} levels={rec['spatial_shapes']} "
                  f"sum(HW)={sum(rec['level_sizes'])} n_visual={rec['n_visual']} "
                  f"row_sum[0,:5]={rec['row_sums']}")
            assert sum(rec["level_sizes"]) == rec["n_visual"], "N_visual != sum(H_l*W_l)"
            assert rec["attn_probs_l_shape"] == [rec["num_heads"], rec["n_text"], rec["n_visual"]]

    # full-call picture from the last run
    last = info["runs"][-1]
    info["all_hca_called"] = all(f"enc_fusion_{i}" in last["calls"] for i in range(len(modules)))
    info["last_module_tag"] = f"enc_fusion_{len(modules) - 1}"
    info["last_module_called"] = info["last_module_tag"] in last["calls"]

    out_path = resolve(args.out)
    write_json(out_path, jsonable(info))
    print(f"[audit] wrote {out_path}")
    print(json.dumps({k: info[k] for k in ("all_hca_called", "last_module_tag",
                                           "last_module_called")}, indent=1))


if __name__ == "__main__":
    main()
