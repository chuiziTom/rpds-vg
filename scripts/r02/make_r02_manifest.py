"""Build the R0.2 image-disjoint validation / held-out-test manifests.

Rules (task book section 5):
  * every image touched by a *sampled* earlier experiment is excluded:
    debug_manifest.csv, eval_manifest.csv, sample_manifest.csv and both R0.1
    manifests;
  * the new validation pool = official val images minus that exclusion;
  * the new test pool = official test images minus official val images minus
    that exclusion (so val and test share no image);
  * natural instruction distribution: queries are sampled uniformly at random
    (not stratified by relation type), then deduplicated to one query per image;
  * seed 20261202; manifests carry no ground truth.

``full_test_manifest.csv`` is the definition of the 4723-query official test
split (the previous round's *full-split* baseline), not a sampled experiment, so
it is not used as an exclusion list — excluding it would leave an empty pool.
That decision is recorded explicitly in split_summary.json.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import PROJECT_ROOT, read_jsonl, resolve, write_json
from rpds.reranking import load_r02_config
from rpds.attention.token_roles import Role, encode_with_roles
from rpds.language.rule_parser import parse_instruction


def csv_images(path: Path):
    if not path.exists():
        return set()
    out = set()
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = row.get("image_path") or ""
            if p:
                out.add(os.path.basename(p))
    return out


def jsonl_images(path: Path):
    if not path.exists():
        return set()
    return {r["filename"] for r in read_jsonl(path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_r02_config(args.config)
    seed = int(cfg["seed"])
    n_val = int(cfg["splits"]["n_val"])
    n_test = int(cfg["splits"]["n_test"])
    out_dir = resolve(cfg["paths"]["results_dir"])
    (out_dir / "manifests").mkdir(parents=True, exist_ok=True)

    per_manifest = {}
    excluded = set()
    for rel in cfg["exclusion"]["manifests"]:
        p = PROJECT_ROOT / rel
        imgs = jsonl_images(p) if p.suffix == ".jsonl" else csv_images(p)
        if not p.exists():
            imgs = set()
        per_manifest[rel] = len(imgs)
        excluded |= imgs
    print("excluded images per manifest:", per_manifest, "union:", len(excluded))

    val_rows = read_jsonl(resolve(cfg["paths"]["annotation_val"]))
    test_rows = read_jsonl(resolve(cfg["paths"]["annotation_test"]))
    val_imgs = {r["filename"] for r in val_rows}
    test_imgs = {r["filename"] for r in test_rows}
    overlap = val_imgs & test_imgs
    print(f"official: val images={len(val_imgs)} test images={len(test_imgs)} overlap={len(overlap)}")

    def pool(rows, allowed):
        return [r for r in rows
                if r["filename"] in allowed
                and str(r["grounding"].get("caption", "")).strip()]

    val_pool = pool(val_rows, val_imgs - excluded)
    test_pool = pool(test_rows, test_imgs - val_imgs - excluded)
    print(f"eligible pools: val queries={len(val_pool)} "
          f"images={len({r['filename'] for r in val_pool})} | "
          f"test queries={len(test_pool)} images={len({r['filename'] for r in test_pool})}")

    tokenizer = None
    if cfg.get("splits", {}).get("natural_distribution", True):
        tokenizer = _tokenizer(cfg)

    def sample(rows, n, split):
        rng = random.Random(seed + (0 if split == "val" else 1))
        order = list(range(len(rows)))
        rng.shuffle(order)
        seen, chosen = set(), []
        for i in order:
            r = rows[i]
            if r["filename"] in seen:
                continue
            seen.add(r["filename"])
            chosen.append(r)
            if len(chosen) >= n:
                break
        print(f"{split}: requested {n}, got {len(chosen)}")
        return chosen

    out_rows = {}
    for split, rows, n in (("val", val_pool, n_val), ("test", test_pool, n_test)):
        chosen = sample(rows, n, split)
        man = []
        for r in chosen:
            parsed = parse_instruction(str(r["grounding"]["caption"]).strip())
            n_tok_target = len(encode_with_roles(tokenizer, parsed).indices(Role.TARGET))
            man.append({
                "sample_key": f"{split}:{r['filename']}",
                "split": split,
                "filename": r["filename"],
                "caption": r["grounding"]["caption"],
                "parser_status": parsed.parse_status,
                "n_parsed_anchors": len(parsed.anchors),
                "n_target_tokens": n_tok_target,
                "attention_ok": None,      # filled by run_r02_inference.py
                "n_candidates": None,      # filled by run_r02_inference.py
            })
        path = out_dir / "manifests" / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for m in man:
                f.write(json.dumps(m) + "\n")
        out_rows[split] = man

    val_set = {m["filename"] for m in out_rows["val"]}
    test_set = {m["filename"] for m in out_rows["test"]}
    summary = {
        "seed": seed,
        "excluded_manifests": per_manifest,
        "excluded_images_union": len(excluded),
        "full_test_manifest_note": (
            "results/full_test_manifest.csv (4723 queries) defines the official test "
            "split used for the previous round's full-split baseline; it is a corpus "
            "definition, not a sampled experiment, so it is NOT used as an exclusion "
            "list. Excluding it would leave an empty test pool."
        ),
        "official": {"val_images": len(val_imgs), "test_images": len(test_imgs),
                     "val_test_image_overlap": len(overlap)},
        "pools": {
            "val_queries": len(val_pool),
            "val_images": len({r["filename"] for r in val_pool}),
            "test_queries": len(test_pool),
            "test_images": len({r["filename"] for r in test_pool}),
        },
        "splits": {},
    }
    for split, man in out_rows.items():
        names = [m["filename"] for m in man]
        summary["splits"][split] = {
            "n": len(man),
            "n_images": len(set(names)),
            "one_instruction_per_image": len(names) == len(set(names)),
            "n_unique_captions": len({m["caption"] for m in man}),
            "parser_status": dict(collections.Counter(m["parser_status"] for m in man)),
            "n_with_target_tokens": sum(1 for m in man if m["n_target_tokens"] > 0),
            "overlap_with_excluded": len(set(names) & excluded),
            "overlap_with_official_val_images": len(set(names) & val_imgs),
            "manifest": str((out_dir / "manifests" / f"{split}.jsonl").relative_to(PROJECT_ROOT)),
        }
    summary["val_test_image_overlap"] = len(val_set & test_set)
    summary["all_exclusions_clean"] = (
        summary["val_test_image_overlap"] == 0
        and all(v["overlap_with_excluded"] == 0 for v in summary["splits"].values())
        and all(s["one_instruction_per_image"] for s in summary["splits"].values())
    )
    write_json(out_dir / "split_summary.json", summary)
    print(json.dumps(summary["splits"], indent=1))
    print("val_test_image_overlap =", summary["val_test_image_overlap"],
          "| all_exclusions_clean =", summary["all_exclusions_clean"])


def _tokenizer(cfg):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    root = os.path.expanduser(cfg["paths"]["bert_dir"])
    path = os.path.join(root, sorted(os.listdir(root))[0]) if os.path.isdir(root) else root
    return AutoTokenizer.from_pretrained(path)


if __name__ == "__main__":
    main()
