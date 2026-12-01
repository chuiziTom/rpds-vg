"""Shared helpers for the RPDS-VG R0.1 experiment."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "r01_attention.yaml"


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def resolve(p: str | os.PathLike) -> Path:
    """Resolve a config path relative to the project root, expanding ~."""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def results_dir(cfg: dict) -> Path:
    d = resolve(cfg["paths"]["results_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def reports_dir(cfg: dict) -> Path:
    d = resolve(cfg["paths"]["reports_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- #
# reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stable_hash(*parts, mod: int = 2**31 - 1) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:16], 16) % mod


# --------------------------------------------------------------------------- #
# third-party repo plumbing
# --------------------------------------------------------------------------- #
def add_aerialvg_to_path(cfg: dict) -> Path:
    repo = resolve(cfg["paths"]["aerialvg_repo"])
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


def install_msdeformattn_python_fallback() -> bool:
    """Make ``MultiScaleDeformableAttention`` usable without the compiled CUDA op.

    The published wheel/`.so` shipped in the upstream repository was built
    against CUDA 11 and cannot be imported here (``libcudart.so.11.0``).
    Upstream already provides ``multi_scale_deformable_attn_pytorch``, an exact
    (bilinear-sampling) reference implementation that the module itself falls
    back to on CPU.  We rebind the autograd Function to that reference so the
    CUDA path also uses it.

    The upstream repository on disk is *not* modified.

    Returns True if the compiled op was already importable (nothing changed).
    """
    import model.AerialVG.ms_deform_attn as msa

    try:  # compiled op importable?
        import MultiScaleDeformableAttention as _C  # noqa: F401

        return True
    except Exception:
        pass

    import torch

    class _PyFallback(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, spatial_shapes, level_start_index,
                    sampling_locations, attention_weights, im2col_step):
            return msa.multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, sampling_locations, attention_weights
            )

    msa.MultiScaleDeformableAttnFunction = _PyFallback
    return False


# --------------------------------------------------------------------------- #
# io
# --------------------------------------------------------------------------- #
def read_jsonl(path: str | os.PathLike) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path, rows: list[dict]) -> None:
    import csv

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    seen = set(fields)
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path) -> list[dict]:
    import csv

    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def jsonable(o):
    """Recursively convert numpy / torch scalars for json dumping."""
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


@contextlib.contextmanager
def timer():
    import time

    t0 = time.time()
    box = {}
    yield box
    box["seconds"] = time.time() - t0


def gpu_peak_memory_mb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def normalise_caption(caption: str) -> str:
    """Apply the same terminal-punctuation workaround the previous round used.

    Upstream ``bertwarper.generate_masks_with_special_tokens_and_transfer_map``
    raises ``RuntimeError: stack expects a non-empty TensorList`` when a caption
    contains none of the special tokens ``[CLS] [SEP] . ?`` - i.e. when the
    caption does not end with a sentence terminator (the AerialVG captions are
    machine-generated and occasionally get truncated).  A single period is
    appended, and this is recorded per sample.

    The workaround is applied identically to every condition, so it cannot bias
    the comparison between conditions.
    """
    s = (caption or "").strip()
    if s and not s.endswith((".", "?", "!")):
        return s + "."
    return s
