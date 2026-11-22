#!/usr/bin/env python3
"""Download the frozen perception/parser models through hf-mirror.

The local HTTP proxy is unusable for Hugging Face CDN hosts, but direct
connections to the CDN work. This script removes proxy environment variables
inside its own process and forces the legacy HTTP path (no Xet).

Downloads only files needed for inference: safetensors weights, configs and
tokenizers. Duplicate .bin/.pt weights are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "grounding-dino-tiny": {
        "repo_id": "IDEA-Research/grounding-dino-tiny",
        "allow_patterns": [
            "model.safetensors",
            "config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.txt",
            "README.md",
        ],
    },
    "sam2.1-hiera-base-plus": {
        "repo_id": "facebook/sam2.1-hiera-base-plus",
        "allow_patterns": [
            "model.safetensors",
            "config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
            "sam2.1_hiera_b+.yaml",
            "README.md",
        ],
    },
    "qwen3-4b-instruct-2507": {
        "repo_id": "Qwen/Qwen3-4B-Instruct-2507",
        "allow_patterns": [
            "model-*.safetensors",
            "model.safetensors.index.json",
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "LICENSE",
            "README.md",
        ],
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODELS),
        choices=list(MODELS),
    )
    parser.add_argument(
        "--report", default=str(PROJECT_ROOT / "reports/model_download.json")
    )
    args = parser.parse_args()

    for key in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
    ):
        os.environ.pop(key, None)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    report = {"timestamp": datetime.now().isoformat(timespec="seconds"), "models": {}}
    for name in args.models:
        spec = MODELS[name]
        print(f"[info] downloading {name} ({spec['repo_id']})", flush=True)
        path = snapshot_download(
            repo_id=spec["repo_id"],
            allow_patterns=spec["allow_patterns"],
        )
        info = api.model_info(spec["repo_id"])
        report["models"][name] = {
            "repo_id": spec["repo_id"],
            "revision": info.sha,
            "snapshot_path": path,
        }
        print(f"[done] {name} -> {path} (revision {info.sha})", flush=True)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[written] {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
