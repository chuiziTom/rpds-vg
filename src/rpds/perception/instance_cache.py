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

CACHE_FORMAT_VERSION = "rpds-cache-v2"
PARSER_VERSION = "rule-v2"
QWEN_PARSER_VERSION = "qwen-v2"
DETECTOR_VERSION = "gdino-v1"
SAM_VERSION = "sam2.1-v1"
SIGLIP2_VERSION = "siglip2-v1"
ROLE_ASSIGNMENT_VERSION = "roles-v2"
FEATURE_GATE_VERSION = "feature-gate-v1"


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
    algorithm_version: str = DETECTOR_VERSION,
) -> str:
    return make_key(
        {
            "format": CACHE_FORMAT_VERSION,
            "kind": "detector",
            "algorithm_version": algorithm_version,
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


def parser_key(
    instruction: str,
    parser_name: str,
    model_id: str | None,
    revision: str | None,
    parser_version: str = PARSER_VERSION,
) -> str:
    return make_key(
        {
            "format": CACHE_FORMAT_VERSION,
            "kind": "parser",
            "parser_version": parser_version,
            "instruction": instruction,
            "parser": parser_name,
            "model_id": model_id,
            "revision": revision,
        }
    )


def role_assignment_key(
    image: Image.Image | np.ndarray,
    instruction: str,
    parser_version: str,
    detector_revision: str | None,
    siglip2_revision: str | None,
    sam_revision: str | None,
    role_config: dict,
    algorithm_version: str = ROLE_ASSIGNMENT_VERSION,
) -> str:
    """Key for cached role assignment.

    It deliberately includes every model revision, the parser version, the full
    role configuration and the algorithm version. Changing role_assignment.py or
    its thresholds must invalidate old roles.
    """
    return make_key(
        {
            "format": CACHE_FORMAT_VERSION,
            "kind": "roles",
            "algorithm_version": algorithm_version,
            "image": image_hash(image),
            "instruction": instruction,
            "parser_version": parser_version,
            "detector_revision": detector_revision,
            "siglip2_revision": siglip2_revision,
            "sam_revision": sam_revision,
            "role_config": role_config,
        }
    )


def prediction_key(
    image: Image.Image | np.ndarray,
    instruction: str,
    model_id: str,
    revision: str | None,
    extra: dict | None = None,
    algorithm_version: str = "pred-v2",
) -> str:
    return make_key(
        {
            "format": CACHE_FORMAT_VERSION,
            "kind": "prediction",
            "algorithm_version": algorithm_version,
            "image": image_hash(image),
            "instruction": instruction,
            "model_id": model_id,
            "revision": revision,
            "extra": extra or {},
        }
    )


def pipeline_key(config: dict) -> str:
    """Stable hash of an end-to-end pipeline configuration snapshot."""
    return make_key(
        {
            "format": CACHE_FORMAT_VERSION,
            "kind": "pipeline",
            "config": config,
        }
    )
