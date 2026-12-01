"""Reduce the attention diagnostics into the numbers quoted in the report.

Two passes are consumed:
  * ``attention_diagnostics.csv``      (all layers, condition A)
  * ``attention_diagnostics_mass.csv`` (layer 5, conditions A/D/E/F)

Everything here is analysis-only; ground truth was already applied when the
diagnostic CSVs were produced.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import load_config, read_csv, resolve, write_json

ROLES = ("Target", "Anchor", "Relation", "All")
METRICS = ("mass_target", "mass_anchor", "mass_joint", "mass_nonannotated",
           "entropy", "effective_tokens")


def fnum(x):
    return None if x in (None, "", "None") else float(x)


def agg(rows, col):
    v = [fnum(r.get(col)) for r in rows]
    v = [x for x in v if x is not None]
    if not v:
        return None
    return {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="val")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = resolve(cfg["paths"]["results_dir"])

    diag = read_csv(out_dir / "attention_diagnostics.csv")
    diag = [r for r in diag if r["split"] == args.split and r["condition"] == "A"]
    outcomes = {}
    psm = out_dir / f"per_sample_metrics_{args.split}.csv"
    if psm.exists():
        for r in read_csv(psm):
            if r["condition"] == "A":
                outcomes[r["sample_key"]] = int(r["top1_hit"])

    out = {}

    # ---- 1. role x layer, head-averaged -------------------------------- #
    by = collections.defaultdict(list)
    for r in diag:
        by[(r["role"], int(r["layer"]))].append(r)
    role_layer = {}
    for (role, layer), rs in sorted(by.items()):
        role_layer.setdefault(role, {})[layer] = {m: agg(rs, m)["mean"] if agg(rs, m) else None
                                                  for m in METRICS}
    out["role_x_layer"] = role_layer

    # ---- 2. role x head at the target module (layer 5) ----------------- #
    by = collections.defaultdict(list)
    for r in diag:
        if int(r["layer"]) == 5:
            by[(r["role"], int(r["head"]))].append(r)
    out["role_x_head_layer5"] = {
        f"{role}/H{head}": {m: (agg(rs, m)["mean"] if agg(rs, m) else None) for m in METRICS}
        for (role, head), rs in sorted(by.items())
    }

    # ---- 3. is role attention actually aligned with the GT role? ------- #
    # compare "does a Target token look inside the target box" against the
    # All-token control
    l5 = [r for r in diag if int(r["layer"]) == 5]
    out["alignment_layer5"] = {
        role: {m: agg([r for r in l5 if r["role"] == role], m)
               for m in ("mass_target", "mass_anchor", "mass_nonannotated")}
        for role in ROLES
    }

    # ---- 4. success vs failure ---------------------------------------- #
    if outcomes:
        for role in ROLES:
            for tag, want in (("success", 1), ("failure", 0)):
                rs = [r for r in l5 if r["role"] == role
                      and outcomes.get(r["sample_key"]) == want]
                out.setdefault("success_failure_layer5", {}).setdefault(role, {})[tag] = {
                    "n": len(rs),
                    "mass_target": agg(rs, "mass_target")["mean"] if rs else None,
                    "mass_anchor": agg(rs, "mass_anchor")["mean"] if rs else None,
                    "mass_nonannotated": agg(rs, "mass_nonannotated")["mean"] if rs else None,
                    "entropy": agg(rs, "entropy")["mean"] if rs else None,
                }

    # ---- 5. relation consistency -------------------------------------- #
    rc = [r for r in l5 if r.get("relation_consistency") not in (None, "", "None")]
    if rc:
        by_rel = collections.defaultdict(list)
        for r in rc:
            by_rel[r["relation_gt"]].append(float(r["relation_consistency"]))
        out["relation_consistency"] = {
            "overall": agg(rc, "relation_consistency"),
            "by_relation": {k: {"mean": float(np.mean(v)), "n": len(v)}
                            for k, v in sorted(by_rel.items())},
        }
        if outcomes:
            for tag, want in (("success", 1), ("failure", 0)):
                rs = [r for r in rc if outcomes.get(r["sample_key"]) == want]
                if rs:
                    out["relation_consistency"][tag] = agg(rs, "relation_consistency")

    # ---- 6. head specialisation --------------------------------------- #
    heads = collections.defaultdict(list)
    for r in l5:
        if r["role"] == "Target":
            heads[int(r["head"])].append(r)
    if heads:
        means = {h: float(np.mean([fnum(x["mass_target"]) for x in rs]))
                 for h, rs in heads.items()}
        out["head_specialisation_layer5"] = {
            "mass_target_by_head": means,
            "max_minus_min": float(max(means.values()) - min(means.values())),
            "ratio_max_over_min": float(max(means.values()) / max(min(means.values()), 1e-9)),
        }

    # ---- 7. does the intervention move attention into the role boxes? -- #
    mass_path = out_dir / "attention_diagnostics_mass.csv"
    if mass_path.exists():
        mrows = read_csv(mass_path)
        mrows = [r for r in mrows if r["split"] == args.split]
        by_cond = collections.defaultdict(list)
        for r in mrows:
            by_cond[(r["condition"], r["role"])].append(r)
        out["intervention_mass_layer5"] = {
            f"{cond}/{role}": {m: (agg(rs, m)["mean"] if agg(rs, m) else None)
                               for m in ("mass_target", "mass_anchor", "mass_nonannotated",
                                         "entropy")}
            for (cond, role), rs in sorted(by_cond.items())
        }

    write_json(out_dir / f"diagnostic_analysis_{args.split}.json", out)

    # ---- console summary ---------------------------------------------- #
    print("== layer-wise, head-averaged (condition A) ==")
    print(f"{'role':>9} {'layer':>5} {'massT':>8} {'massA':>8} {'massNon':>8} {'entropy':>8} {'effTok':>9}")
    for role in ROLES:
        for layer, d in sorted(role_layer.get(role, {}).items()):
            print(f"{role:>9} {layer:>5} {d['mass_target']:>8.4f} {d['mass_anchor']:>8.4f} "
                  f"{d['mass_nonannotated']:>8.4f} {d['entropy']:>8.3f} {d['effective_tokens']:>9.1f}")
    print()
    print("== success vs failure (layer 5) ==")
    for role, d in out.get("success_failure_layer5", {}).items():
        s, f = d.get("success", {}), d.get("failure", {})
        print(f"{role:>9} massT success={s.get('mass_target')} failure={f.get('mass_target')}")
    print()
    print("== relation consistency ==", json.dumps(out.get("relation_consistency"), indent=1)[:600])
    print()
    print("== head specialisation ==", json.dumps(out.get("head_specialisation_layer5"), indent=1))
    if "intervention_mass_layer5" in out:
        print()
        print("== intervention attention mass (layer 5) ==")
        for k, d in out["intervention_mass_layer5"].items():
            if k.endswith("/Target") or k.endswith("/All"):
                print(f"{k:>18} massT={d['mass_target']:.4f} massA={d['mass_anchor']:.4f} "
                      f"non={d['mass_nonannotated']:.4f}")


if __name__ == "__main__":
    main()
