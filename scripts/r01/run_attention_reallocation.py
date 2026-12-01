"""Run the A-F attention-reallocation conditions (GT-FREE process).

This script never opens an annotation file.  It writes only:

* ``predictions_<split>.jsonl``      top-5 boxes/scores/latency per condition
* ``attention_condition_stats.csv``  entropy / KL / sink mass per head
* ``reallocation_coverage.csv``      which samples actually got an intervention

Ground truth enters only in ``analyze_r01_results.py`` and in the optional
``--conditions`` attention-mass pass of ``run_attention_diagnostic.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import (load_config, normalise_caption, read_jsonl, resolve, set_seed,
                         write_csv, write_json)
from rpds.attention.capture import AttentionInstrumentation
from rpds.attention.reallocation import (CONDITION_NAMES, CONDITIONS, make_reallocator,
                                         row_entropy)
from rpds.evaluation.selection import assert_no_gt, select_topk
from rpds.language.rule_parser import parse_instruction
from rpds.attention.token_roles import Role, encode_with_roles


class ConditionCallback:
    """Applies a reallocator on the target module and records GT-free statistics."""

    def __init__(self, realloc, target_tag, measure_heads=(0, 1, 2, 3)):
        self.realloc = realloc
        self.target_tag = target_tag
        self.measure_heads = set(measure_heads)
        self.rows = []
        self.applied = False
        self.skip_reason = None
        self._t_idx = realloc.roles.indices(Role.TARGET)
        self._a_idx = realloc.roles.indices(Role.ANCHOR)
        self._r_idx = realloc.roles.indices(Role.RELATION)

    def __call__(self, probs, probe):
        if probe.tag != self.target_tag:
            return None
        valid = torch.ones(probs.shape[-1], dtype=torch.bool, device=probs.device)
        if probe.mask_v is not None:
            valid = ~probe.mask_v[0].to(probs.device)
        with torch.no_grad():
            new = self.realloc(probs, probe)
            if new is None:
                new = probs
                self.skip_reason = self.realloc.skipped_reason
            else:
                self.applied = True
            self._record(probs, new, valid)
        return new

    def _record(self, orig, new, valid):
        for h in range(orig.shape[0]):
            if h not in self.measure_heads:
                continue
            p0, p1 = orig[h].float(), new[h].float()
            ent0 = row_entropy(p0, valid)
            ent1 = row_entropy(p1, valid)
            kl = (p0.clamp_min(1e-12) *
                  (p0.clamp_min(1e-12).log() - p1.clamp_min(1e-12).log())).sum(-1)
            s_new = p1.mean(dim=0)
            k = max(1, int(round(0.01 * int(valid.sum()))))
            sink_mass = float(torch.topk(s_new[valid], k).values.sum())
            self.rows.append({
                "head": h,
                "entropy_all": float(ent0.mean()),
                "entropy_target": float(ent0[self._t_idx].mean()) if self._t_idx else None,
                "entropy_anchor": float(ent0[self._a_idx].mean()) if self._a_idx else None,
                "entropy_relation": float(ent0[self._r_idx].mean()) if self._r_idx else None,
                "entropy_all_after": float(ent1.mean()),
                "eff_tokens_all": float(ent0.exp().mean()),
                "kl_mean": float(kl.mean()),
                "kl_max": float(kl.max()),
                "sink_mass_top1pct": sink_mass,
                "n_visual": int(valid.sum()),
            })


def _flush(pred_path, pred_rows, stat_path, stat_rows, cov_path, cov_rows):
    with open(pred_path, "w", encoding="utf-8") as f:
        for r in pred_rows:
            f.write(json.dumps(r) + "\n")
    if stat_rows:
        write_csv(stat_path, stat_rows)
    if cov_rows:
        write_csv(cov_path, cov_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--conditions", default="A,B,C,D,E,F")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    conds = [c.strip().upper() for c in args.conditions.split(",") if c.strip()]
    for c in conds:
        assert c in CONDITIONS, c

    out_dir = resolve(cfg["paths"]["results_dir"])
    manifest = read_jsonl(out_dir / "manifests" / f"{args.split}.jsonl")
    if args.limit:
        manifest = manifest[: args.limit]
    image_dir = resolve(cfg["paths"]["image_dir"])

    from rpds.model_runner import AerialVGRunner

    runner = AerialVGRunner(cfg)
    target_tag = "enc_fusion_5"
    pred_path = out_dir / f"predictions_{args.split}{args.out_tag}.jsonl"
    stats_path = out_dir / f"attention_condition_stats_{args.split}{args.out_tag}.csv"
    cov_path = out_dir / f"reallocation_coverage_{args.split}{args.out_tag}.csv"

    pred_rows, stat_rows, cov_rows = [], [], []
    done = set()
    if args.skip_existing and pred_path.exists():
        pred_rows = read_jsonl(pred_path)
        done = {(r["sample_key"], r["condition"]) for r in pred_rows}
        print(f"[realloc] resuming with {len(done)} finished (sample, condition) rows")

    # latency warm-up (excluded from the reported latency)
    if manifest:
        wpath = os.path.join(image_dir, manifest[0]["filename"])
        for _ in range(2):
            runner.infer(wpath, manifest[0]["caption"], instrumentation=None)
        if runner.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(runner.device)

    t_start = time.time()
    for i, rec in enumerate(manifest):
        assert_no_gt(rec)
        image_path = os.path.join(image_dir, rec["filename"])
        caption = normalise_caption(rec["caption"])
        punct_fix = (caption != rec["caption"].strip())
        parsed = parse_instruction(caption)
        roles = encode_with_roles(runner.tokenizer, parsed,
                                  max_text_len=int(cfg["runtime"]["max_text_len"]))
        if roles.status not in ("ok", "truncated"):
            print(f"[realloc] WARNING tokenizer status {roles.status} for {rec['sample_key']}")
        n_t = len(roles.indices(Role.TARGET))
        n_a = len(roles.indices(Role.ANCHOR))
        n_r = len(roles.indices(Role.RELATION))

        for cond in conds:
            if (rec["sample_key"], cond) in done:
                continue
            realloc = make_reallocator(cond, cfg, roles, roles.relation, rec["sample_key"])
            cb = ConditionCallback(realloc, target_tag)
            inst = AttentionInstrumentation(runner.model, cb)
            out = runner.infer(image_path, caption, instrumentation=inst)
            _, top5_boxes = select_topk(out["scores"], out["boxes"], 5)
            pred_rows.append({
                "sample_key": rec["sample_key"], "split": args.split, "condition": cond,
                "condition_name": CONDITION_NAMES[cond], "stratum": rec["stratum"],
                "parse_status": parsed.parse_status, "parsed_relation": roles.relation,
                "latency_ms": out["latency_ms"],
                "top5_boxes": json.dumps([[round(v, 6) for v in b] for b in top5_boxes.tolist()]),
                "top5_scores": json.dumps([round(v, 6) for v in
                                           out["scores"].topk(5).values.tolist()]),
                "applied": bool(cb.applied), "skip_reason": cb.skip_reason,
                "n_role_target": n_t, "n_role_anchor": n_a, "n_role_relation": n_r,
                "n_text": roles.n_tokens, "punct_fix": bool(punct_fix),
            })
            for s in cb.rows:
                stat_rows.append({"sample_key": rec["sample_key"], "split": args.split,
                                  "condition": cond, **s})
            cov_rows.append({
                "sample_key": rec["sample_key"], "split": args.split, "condition": cond,
                "stratum": rec["stratum"], "parse_status": parsed.parse_status,
                "parsed_relation": roles.relation, "applied": bool(cb.applied),
                "skip_reason": cb.skip_reason,
            })
        if (i + 1) % 10 == 0:
            print(f"[realloc] {i+1}/{len(manifest)} samples ({time.time() - t_start:.0f}s)",
                  flush=True)
            _flush(pred_path, pred_rows, stats_path, stat_rows, cov_path, cov_rows)

    _flush(pred_path, pred_rows, stats_path, stat_rows, cov_path, cov_rows)
    peak = runner.peak_memory_mb()
    write_json(out_dir / f"reallocation_run{args.out_tag}.json", {
        "split": args.split, "conditions": conds, "n_samples": len(manifest),
        "seconds": time.time() - t_start, "peak_gpu_mb": peak,
        "target_module": target_tag, "device": str(runner.device),
        "msdeformattn_native_op": runner.op_is_native,
    })
    print(f"[realloc] done in {time.time() - t_start:.0f}s peak_gpu={peak:.0f}MB")


if __name__ == "__main__":
    main()
