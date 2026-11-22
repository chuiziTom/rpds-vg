"""Versioned JSON cache for parser, detector, role and prediction outputs.

A key must cover image content, model identity/revision, instruction and all
parameters that can change the result. Cache hits are only valid when every
component of the key matches.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CACHE_FORMAT_VERSION = "rpds-cache-v1"


def image_hash(image: Image.Image | np.ndarray) -> str:
    if isinstance(image, Image.Image):
        payload = image.convert("RGB").tobytes()
    else:
        payload = np.asarray(image).tobytes()
    return hashlib.sha256(payload).hexdigest()


def make_key(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class JsonCache:
    def __init__(self, root: str | Path, namespace: str) -> None:
        self.root = Path(root) / namespace
        self.namespace = namespace

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            # A corrupt cache entry must not crash an experiment; it is
            # recorded as a miss and recomputed.
            return None

    def set(self, key: str, value: dict) -> Path:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
        os.replace(tmp, path)
        return path


def detector_key(
    image: Image.Image | np.ndarray,
    prompt: str,
    model_id: str,
    revision: str | None,
    box_threshold: float,
    text_threshold: float,
    nms_iou_threshold: float,
    max_instances: int,
) -> str:
    return make_key(
        {
            "format": CACHE_FORMAT_VERSION,
            "kind": "detector",
            "image": image_hash(image),
            "prompt": prompt,
            "model_id": model_id,
            "revision": revision,
            "box_threshold": box_threshold,
            "text_threshold": text_threshold,
            "nms_iou_threshold": nms_iou_threshold,
            "max_instances": max_instances,
        }
    )


def parser_key(instruction: str, parser_name: str, model_id: str | None, revision: str | None) -> str:
    return make_key(
        {
            "format": CACHE_FORMAT_VERSION,
            "kind": "parser",
            "instruction": instruction,
            "parser": parser_name,
            "model_id": model_id,
            "revision": revision,
        }
    )


def prediction_key(
    image: Image.Image | np.ndarray,
    instruction: str,
    model_id: str,
    revision: str | None,
    extra: dict | None = None,
) -> str:
    return make_key(
        {
            "format": CACHE_FORMAT_VERSION,
            "kind": "prediction",
            "image": image_hash(image),
            "instruction": instruction,
            "model_id": model_id,
            "revision": revision,
            "extra": extra or {},
        }
    )
