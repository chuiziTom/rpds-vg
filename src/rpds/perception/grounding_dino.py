"""Grounding DINO (HF Transformers) candidate detection.

The model is frozen. Prompts combine instruction-derived phrases with a fixed
UAV vocabulary; detections keep their original scores and are deduplicated with
per-category NMS so overlapping objects of different classes survive.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from rpds.evaluation.metrics import box_iou
from rpds.language.rule_parser import CATEGORY_SYNONYMS
from rpds.language.schema import ParsedInstruction

DETERMINER_RE = re.compile(r"^(a|an|the|this|that|these|those)\s+", re.I)


@dataclass
class DetectedInstance:
    instance_id: int
    category: str
    bbox: list[float]  # xyxy pixels in the original image
    detection_confidence: float
    phrase: str = ""
    phrase_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "instance_id": self.instance_id,
            "category": self.category,
            "bbox": [round(float(v), 2) for v in self.bbox],
            "detection_confidence": round(float(self.detection_confidence), 4),
            "phrase": self.phrase,
            "phrase_scores": {
                k: round(float(v), 4) for k, v in self.phrase_scores.items()
            },
        }


def _clean_phrase(text: str) -> str:
    return DETERMINER_RE.sub("", (text or "").strip().lower()).strip()


def category_from_phrase(phrase: str) -> str:
    words = re.findall(r"[a-zA-Z\-]+", (phrase or "").lower())
    for word in words:
        if word in CATEGORY_SYNONYMS:
            return CATEGORY_SYNONYMS[word]
    return words[-1] if words else "object"


def build_prompts(parsed: ParsedInstruction | None, vocabulary: list[str]) -> tuple[str, list[str]]:
    """Build a Grounding DINO prompt and the ordered phrase list."""
    phrases: list[str] = []
    if parsed is not None and parsed.target is not None:
        phrases.append(_clean_phrase(parsed.target.phrase))
        for anchor in parsed.anchors:
            phrases.append(_clean_phrase(anchor.phrase))
    phrases.extend(_clean_phrase(v) for v in vocabulary)
    seen: set[str] = set()
    ordered: list[str] = []
    for phrase in phrases:
        if phrase and phrase not in seen:
            seen.add(phrase)
            ordered.append(phrase)
    if not ordered:
        raise ValueError("empty prompt vocabulary")
    return ". ".join(ordered) + ".", ordered


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        ious = box_iou(boxes[current][None, :], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return keep


class GroundingDINODetector:
    """Frozen Grounding DINO with lazy loading."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        device: str = "cuda:0",
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
        nms_iou_threshold: float = 0.50,
        max_instances: int = 100,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.max_instances = max_instances
        self.revision = revision
        self.local_files_only = local_files_only
        self._processor = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import (  # noqa: PLC0415
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
        )

        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            revision=self.revision,
            local_files_only=self.local_files_only,
        )
        self._model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_id,
                revision=self.revision,
                local_files_only=self.local_files_only,
            )
            .to(self.device)
            .eval()
        )

    def detect(
        self, image: Image.Image, parsed: ParsedInstruction | None, vocabulary: list[str]
    ) -> tuple[list[DetectedInstance], dict]:
        self._load()
        image = image.convert("RGB")
        prompt, prompt_phrases = build_prompts(parsed, vocabulary)
        inputs = self._processor(
            images=image, text=prompt, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            outputs = self._model(**inputs)
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]

        boxes = results["boxes"].detach().cpu().numpy().astype(np.float32)
        scores = results["scores"].detach().cpu().numpy().astype(np.float32)
        labels = results.get("text_labels") or results.get("labels") or []

        grouped: dict[str, list[int]] = {}
        for idx, label in enumerate(labels):
            category = category_from_phrase(str(label))
            grouped.setdefault(category, []).append(idx)

        kept: list[int] = []
        for category, indices in grouped.items():
            local = nms_numpy(
                boxes[indices], scores[indices], self.nms_iou_threshold
            )
            kept.extend(indices[i] for i in local)
        kept = sorted(set(kept), key=lambda i: -float(scores[i]))[: self.max_instances]

        instances: list[DetectedInstance] = []
        for new_id, idx in enumerate(kept, start=1):
            label = str(labels[idx]) if idx < len(labels) else "object"
            instances.append(
                DetectedInstance(
                    instance_id=new_id,
                    category=category_from_phrase(label),
                    bbox=boxes[idx].tolist(),
                    detection_confidence=float(scores[idx]),
                    phrase=label,
                    phrase_scores={label: float(scores[idx])},
                )
            )
        meta = {
            "model_id": self.model_id,
            "revision": self.revision,
            "prompt": prompt,
            "prompt_phrases": prompt_phrases,
            "box_threshold": self.box_threshold,
            "text_threshold": self.text_threshold,
            "nms_iou_threshold": self.nms_iou_threshold,
            "raw_detections": int(len(boxes)),
            "kept_detections": len(instances),
        }
        return instances, meta
