"""SAM 2.1 instance segmentation from detected boxes (HF Transformers).

The image encoder is run once per image; box prompts are decoded in chunks from
the cached embedding. A failed or empty mask falls back to the box rectangle and
is recorded explicitly, so one bad instance cannot crash a batch.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from rpds.perception.grounding_dino import DetectedInstance


@dataclass
class SegmentedInstance:
    instance_id: int
    category: str
    bbox: list[float]
    detection_confidence: float
    phrase: str
    phrase_scores: dict[str, float]
    mask: np.ndarray = field(repr=False)
    mask_area: int
    mask_iou_score: float
    mask_source: str  # sam2 | bbox_fallback
    mask_empty: bool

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
            "mask_area": int(self.mask_area),
            "mask_iou_score": round(float(self.mask_iou_score), 4),
            "mask_source": self.mask_source,
            "mask_empty": bool(self.mask_empty),
        }


def _bbox_rectangle_mask(bbox: list[float], height: int, width: int) -> np.ndarray:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
    y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
    mask = np.zeros((height, width), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


class Sam2Segmenter:
    def __init__(
        self,
        model_id: str = "facebook/sam2.1-hiera-base-plus",
        device: str = "cuda:0",
        revision: str | None = None,
        local_files_only: bool = False,
        chunk_size: int = 25,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.revision = revision
        self.local_files_only = local_files_only
        self.chunk_size = chunk_size
        self._processor = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import Sam2Model, Sam2Processor  # noqa: PLC0415

        self._processor = Sam2Processor.from_pretrained(
            self.model_id,
            revision=self.revision,
            local_files_only=self.local_files_only,
        )
        self._model = (
            Sam2Model.from_pretrained(
                self.model_id,
                revision=self.revision,
                local_files_only=self.local_files_only,
            )
            .to(self.device)
            .eval()
        )

    def _decode(
        self,
        embeddings: list[torch.Tensor],
        input_boxes: torch.Tensor,
        original_sizes: torch.Tensor,
        height: int,
        width: int,
        instances: list[DetectedInstance],
    ) -> list[SegmentedInstance]:
        with torch.inference_mode():
            outputs = self._model(
                image_embeddings=embeddings,
                input_boxes=input_boxes,
                multimask_output=True,
            )
        masks = self._processor.post_process_masks(
            outputs.pred_masks.cpu(), original_sizes.cpu()
        )[0]
        iou_scores = outputs.iou_scores.detach().cpu().numpy()

        results: list[SegmentedInstance] = []
        for idx, instance in enumerate(instances):
            scores = iou_scores[0, idx]
            best = int(np.argmax(scores))
            mask = masks[idx, best].numpy().astype(bool)
            empty = bool(mask.sum() == 0)
            source = "sam2"
            if empty:
                mask = _bbox_rectangle_mask(instance.bbox, height, width)
                source = "bbox_fallback"
            results.append(
                SegmentedInstance(
                    instance_id=instance.instance_id,
                    category=instance.category,
                    bbox=instance.bbox,
                    detection_confidence=instance.detection_confidence,
                    phrase=instance.phrase,
                    phrase_scores=instance.phrase_scores,
                    mask=mask,
                    mask_area=int(mask.sum()),
                    mask_iou_score=float(scores[best]),
                    mask_source=source,
                    mask_empty=empty,
                )
            )
        return results

    def segment(
        self, image: Image.Image, instances: list[DetectedInstance]
    ) -> tuple[list[SegmentedInstance], dict]:
        self._load()
        image = image.convert("RGB")
        width, height = image.size
        if not instances:
            return [], {
                "model_id": self.model_id,
                "revision": self.revision,
                "num_instances": 0,
                "num_empty": 0,
                "num_fallback": 0,
                "seconds": 0.0,
            }

        started = time.perf_counter()
        boxes = [list(instance.bbox) for instance in instances]
        inputs = self._processor(
            images=image, input_boxes=[boxes], return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            embeddings = self._model.get_image_embeddings(inputs["pixel_values"])
        all_boxes = inputs["input_boxes"]  # [1, N, 4]
        original_sizes = inputs["original_sizes"]

        results: list[SegmentedInstance] = []
        for start in range(0, len(instances), self.chunk_size):
            chunk_instances = instances[start : start + self.chunk_size]
            chunk_boxes = all_boxes[:, start : start + self.chunk_size, :]
            try:
                results.extend(
                    self._decode(
                        embeddings,
                        chunk_boxes,
                        original_sizes,
                        height,
                        width,
                        chunk_instances,
                    )
                )
            except Exception:  # noqa: BLE001 - per-instance fallback below
                for instance in chunk_instances:
                    try:
                        single = all_boxes[:, start : start + 1, :]
                        results.extend(
                            self._decode(
                                embeddings,
                                single,
                                original_sizes,
                                height,
                                width,
                                [instance],
                            )
                        )
                    except Exception:  # noqa: BLE001
                        mask = _bbox_rectangle_mask(instance.bbox, height, width)
                        results.append(
                            SegmentedInstance(
                                instance_id=instance.instance_id,
                                category=instance.category,
                                bbox=instance.bbox,
                                detection_confidence=instance.detection_confidence,
                                phrase=instance.phrase,
                                phrase_scores=instance.phrase_scores,
                                mask=mask,
                                mask_area=int(mask.sum()),
                                mask_iou_score=0.0,
                                mask_source="bbox_fallback",
                                mask_empty=True,
                            )
                        )

        meta = {
            "model_id": self.model_id,
            "revision": self.revision,
            "num_instances": len(instances),
            "num_empty": sum(result.mask_empty for result in results),
            "num_fallback": sum(
                result.mask_source == "bbox_fallback" for result in results
            ),
            "seconds": round(time.perf_counter() - started, 3),
        }
        return results, meta
