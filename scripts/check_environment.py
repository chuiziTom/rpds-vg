#!/usr/bin/env python3
"""RPDS-VG Phase 0 environment probe.

Collects hardware, driver, CUDA/PyTorch, package, disk and asset facts into a
JSON file. Safe to run with any Python 3.9+ interpreter; optional dependencies
(torch, huggingface_hub) are reported as missing instead of aborting.

Example:
    python scripts/check_environment.py --output reports/environment_probe.json
    python scripts/check_environment.py --network        # also probe endpoints
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AERIALVG_REPO = PROJECT_ROOT / "third_party" / "AerialVG"
AERIALVG_CKPT = PROJECT_ROOT / "checkpoints" / "aerialvg.pth"
DATA_ROOT = PROJECT_ROOT / "data" / "AerialVG"
BERT_CACHE = (
    Path.home()
    / ".cache/huggingface/hub/models--bert-base-uncased"
)


def _run(cmd: list[str], timeout: int = 30) -> dict:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:  # noqa: BLE001 - probe must never abort
        return {"cmd": cmd, "error": f"{type(exc).__name__}: {exc}"}


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def probe_torch() -> dict:
    info: dict = {"installed": _version("torch") is not None}
    if not info["installed"]:
        return info
    try:
        import torch  # noqa: PLC0415 - optional probe
    except Exception as exc:  # noqa: BLE001
        info["import_error"] = f"{type(exc).__name__}: {exc}"
        return info
    info.update(
        {
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
        }
    )
    if torch.cuda.is_available():
        info["devices"] = [
            {
                "index": idx,
                "name": torch.cuda.get_device_name(idx),
                "capability": list(torch.cuda.get_device_capability(idx)),
                "total_memory_gb": round(
                    torch.cuda.get_device_properties(idx).total_memory / 1e9, 2
                ),
            }
            for idx in range(torch.cuda.device_count())
        ]
    return info


def probe_network(endpoints: list[tuple[str, str]], timeout: int = 12) -> list[dict]:
    import urllib.request

    results = []
    for name, url in endpoints:
        try:
            request = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = response.status
            results.append({"name": name, "url": url, "status": status, "ok": True})
        except Exception as exc:  # noqa: BLE001 - report, do not abort
            results.append(
                {
                    "name": name,
                    "url": url,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "reports" / "environment_probe.json"),
        help="Where to write the JSON probe.",
    )
    parser.add_argument(
        "--network", action="store_true", help="Probe network endpoints too."
    )
    parser.add_argument(
        "--skip-hash", action="store_true", help="Skip SHA256 of the 725MB checkpoint."
    )
    args = parser.parse_args()

    os_release = {}
    release_path = Path("/etc/os-release")
    if release_path.exists():
        for line in release_path.read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                os_release[key] = value.strip('"')

    disk = shutil.disk_usage(PROJECT_ROOT)
    meminfo = {}
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            meminfo[key] = rest.strip()

    repo_commit = None
    if (AERIALVG_REPO / ".git").exists():
        commit = _run(["git", "-C", str(AERIALVG_REPO), "rev-parse", "HEAD"])
        repo_commit = commit.get("stdout") or commit.get("stderr")

    checkpoint = {"path": str(AERIALVG_CKPT), "exists": AERIALVG_CKPT.exists()}
    if AERIALVG_CKPT.exists():
        checkpoint["size_bytes"] = AERIALVG_CKPT.stat().st_size
        if not args.skip_hash:
            checkpoint["sha256"] = _sha256(AERIALVG_CKPT)

    hf_token_file = Path.home() / ".cache/huggingface/token"
    probe = {
        "timestamp": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "os_release": os_release,
            "gcc": _run(["gcc", "--version"]).get("stdout", "").splitlines()[:1],
        },
        "gpu": {
            "nvidia_smi": _run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,memory.used,compute_cap",
                    "--format=csv,noheader",
                ]
            ).get("stdout", ""),
            "torch": probe_torch(),
        },
        "cuda_toolkit": {
            "nvcc": _run(["nvcc", "--version"]).get("stdout", ""),
            "local_cuda_dirs": [
                str(p) for p in Path("/usr/local").glob("cuda*") if p.is_dir()
            ],
        },
        "packages": {
            name: _version(name)
            for name in [
                "torch",
                "torchvision",
                "transformers",
                "timm",
                "huggingface_hub",
                "accelerate",
                "safetensors",
                "numpy",
                "pillow",
                "opencv-python-headless",
                "opencv-python",
                "scipy",
                "scikit-image",
                "pycocotools",
                "ninja",
            ]
        },
        "memory": meminfo,
        "disk": {
            "path": str(PROJECT_ROOT),
            "total_gb": round(disk.total / 1e9, 1),
            "used_gb": round(disk.used / 1e9, 1),
            "free_gb": round(disk.free / 1e9, 1),
        },
        "huggingface": {
            "HF_ENDPOINT": os.environ.get("HF_ENDPOINT"),
            "HF_TOKEN_set": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
            "token_file_exists": hf_token_file.exists(),
            "hub_cache": str(Path.home() / ".cache/huggingface/hub"),
        },
        "assets": {
            "aerialvg_repo": {
                "path": str(AERIALVG_REPO),
                "exists": AERIALVG_REPO.exists(),
                "commit": repo_commit,
            },
            "aerialvg_checkpoint": checkpoint,
            "bert_cache": {
                "path": str(BERT_CACHE),
                "exists": BERT_CACHE.exists(),
                "snapshots": sorted(
                    p.name for p in (BERT_CACHE / "snapshots").glob("*")
                )
                if BERT_CACHE.exists()
                else [],
            },
            "dataset_root": {
                "path": str(DATA_ROOT),
                "exists": DATA_ROOT.exists(),
                "files": sum(1 for _ in DATA_ROOT.rglob("*")) if DATA_ROOT.exists() else 0,
            },
        },
    }

    if args.network:
        probe["network"] = probe_network(
            [
                ("huggingface", "https://huggingface.co"),
                ("hf_mirror", "https://hf-mirror.com"),
                ("github", "https://github.com"),
                ("pypi_aliyun", "https://mirrors.aliyun.com/pypi/simple/"),
                ("modelscope", "https://www.modelscope.cn"),
                ("conda_forge", "https://conda.anaconda.org/conda-forge/"),
            ]
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(probe, indent=2, ensure_ascii=False))
    print(json.dumps(probe, indent=2, ensure_ascii=False))
    print(f"\n[written] {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
