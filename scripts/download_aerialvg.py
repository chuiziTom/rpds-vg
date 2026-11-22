#!/usr/bin/env python3
"""Download the gated AerialVG dataset after the user has accepted its terms.

This script never bypasses Hugging Face gated access. It requires a token whose
owner has been granted access to ``IPEC-COMMUNITY/AerialVG``.

Prerequisite (one-time, done by the user):
  1. Sign in at https://huggingface.co/datasets/IPEC-COMMUNITY/AerialVG
  2. Accept the non-commercial terms
  3. Run ``hf auth login`` (or export HF_TOKEN) on this machine

Why a custom HTTP engine: the local proxy is unreachable for Hugging Face CDN
hosts, and ``huggingface_hub``'s HEAD-first flow is slow/fragile here. The HTTP
engine issues plain GETs through ``hf-mirror.com`` with redirects enabled and
bypasses proxy environment variables inside this process.

Examples:
  HF_ENDPOINT=https://hf-mirror.com python scripts/download_aerialvg.py --engine http --workers 24
  python scripts/download_aerialvg.py --engine hf
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "IPEC-COMMUNITY/AerialVG"
DEFAULT_LOCAL_DIR = PROJECT_ROOT / "data" / "AerialVG"
ALLOW_PATTERNS = ("images/", "annotation/")
ALLOW_FILES = ("README.md",)


def _disable_proxy_env() -> None:
    """Ignore the broken local proxy for this process only."""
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


def _selected(path: str) -> bool:
    return path.startswith(ALLOW_PATTERNS) or path in ALLOW_FILES


def _http_engine(
    endpoint: str,
    repo_id: str,
    local_dir: Path,
    token: str,
    workers: int,
    retries: int,
) -> dict:
    import requests
    from huggingface_hub import HfApi

    api = HfApi(endpoint=endpoint, token=token)
    info = api.dataset_info(repo_id, files_metadata=True)
    files = [
        (s.rfilename, getattr(s, "size", None))
        for s in info.siblings
        if _selected(s.rfilename) and not s.rfilename.endswith(".DS_Store")
    ]
    files.sort()
    if not files:
        raise SystemExit("No files selected; check the repository listing.")

    local = threading.local()

    def session() -> requests.Session:
        if not hasattr(local, "session"):
            sess = requests.Session()
            sess.trust_env = False
            local.session = sess
        return local.session

    def fetch(item: tuple[str, int | None]) -> tuple[str, str]:
        path, expected_size = item
        target = local_dir / path
        if target.exists() and (
            expected_size is None or target.stat().st_size == expected_size
        ):
            return path, "skip"
        url = f"{endpoint}/datasets/{repo_id}/resolve/main/{quote(path, safe='/')}"
        last_error = ""
        for attempt in range(retries):
            try:
                response = session().get(
                    url,
                    headers={"Authorization": f"Bearer {token}"},
                    stream=True,
                    timeout=(10, 180),
                    allow_redirects=True,
                )
                if response.status_code != 200:
                    last_error = f"HTTP {response.status_code}: {response.text[:120]}"
                    if response.status_code in (401, 403, 404):
                        break
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = Path(str(target) + ".part")
                    with tmp.open("wb") as handle:
                        for chunk in response.iter_content(1 << 20):
                            if chunk:
                                handle.write(chunk)
                    size = tmp.stat().st_size
                    if expected_size is not None and size != expected_size:
                        last_error = f"size mismatch {size} != {expected_size}"
                        tmp.unlink(missing_ok=True)
                    else:
                        tmp.replace(target)
                        return path, "ok"
            except Exception as exc:  # noqa: BLE001 - recorded per file
                last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2**attempt, 8))
        return path, f"error: {last_error}"

    started = time.perf_counter()
    done = 0
    failures: dict[str, str] = {}
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fetch, item): item for item in files}
        for future in as_completed(futures):
            path, status = future.result()
            with lock:
                done += 1
                if status.startswith("error"):
                    failures[path] = status
                if done % 100 == 0 or done == len(files):
                    print(
                        f"[{done}/{len(files)}] failures={len(failures)} "
                        f"elapsed={time.perf_counter() - started:.0f}s",
                        flush=True,
                    )

    images = [p for p in local_dir.rglob("images/*") if p.is_file()]
    annotations = [p for p in local_dir.rglob("annotation/*") if p.is_file()]
    return {
        "engine": "http",
        "num_requested": len(files),
        "num_images": len(images),
        "num_annotation_files": len(annotations),
        "total_bytes": sum(p.stat().st_size for p in images + annotations),
        "failures": failures,
        "seconds": round(time.perf_counter() - started, 1),
    }


def _hf_engine(
    endpoint: str, repo_id: str, local_dir: Path, token: str
) -> dict:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        allow_patterns=["annotation/*", "images/*", "README.md"],
        token=token,
    )
    files = [p for p in local_dir.rglob("*") if p.is_file() and ".cache" not in p.parts]
    images = [p for p in files if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    annotations = [p for p in files if p.suffix == ".jsonl"]
    return {
        "engine": "hf",
        "num_images": len(images),
        "num_annotation_files": len(annotations),
        "total_bytes": sum(p.stat().st_size for p in files),
        "failures": {},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--local-dir", default=str(DEFAULT_LOCAL_DIR))
    parser.add_argument("--force", action="store_true", help="Allow a non-empty target dir.")
    parser.add_argument(
        "--report", default=str(PROJECT_ROOT / "reports" / "dataset_download.json")
    )
    parser.add_argument("--engine", choices=["auto", "http", "hf"], default="auto")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    _disable_proxy_env()

    from huggingface_hub import get_token
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    local_dir = Path(args.local_dir)
    if local_dir.exists() and any(local_dir.iterdir()) and not args.force:
        raise SystemExit(
            f"Refusing to write into non-empty {local_dir}. Use --force to resume/overwrite."
        )
    local_dir.mkdir(parents=True, exist_ok=True)

    token = get_token()
    if not token:
        raise SystemExit(
            "No Hugging Face token found.\n"
            "  1. Accept the terms at https://huggingface.co/datasets/IPEC-COMMUNITY/AerialVG\n"
            "  2. Run: hf auth login   (or export HF_TOKEN=...)\n"
            "The token is never printed by this script."
        )

    endpoint = (os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com").rstrip("/")
    print(f"[info] endpoint={endpoint} engine={args.engine} workers={args.workers}")

    engine = args.engine
    try:
        if engine in ("auto", "http"):
            result = _http_engine(
                endpoint,
                args.repo_id,
                local_dir,
                token,
                workers=args.workers,
                retries=args.retries,
            )
        else:
            result = _hf_engine(endpoint, args.repo_id, local_dir, token)
    except GatedRepoError as exc:
        raise SystemExit(
            "Gated access denied. Confirm that the token owner accepted the dataset terms."
        ) from exc
    except HfHubHTTPError as exc:
        if engine == "http":
            raise
        print(f"[warn] HF engine failed ({exc}); falling back to HTTP engine")
        result = _http_engine(
            endpoint,
            args.repo_id,
            local_dir,
            token,
            workers=args.workers,
            retries=args.retries,
        )

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "repo_id": args.repo_id,
        "local_dir": str(local_dir),
        "endpoint": endpoint,
        **result,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[written] {report_path}")
    return 0 if not result.get("failures") else 1


if __name__ == "__main__":
    raise SystemExit(main())
