"""Frozen AerialVG inference adapter.

The public entry point is :meth:`AerialVGAdapter.predict`, which accepts only an
image and an instruction. Ground-truth boxes are deliberately not part of the
inference API; evaluation consumes predictions afterwards (see
``rpds.evaluation.metrics``).

The upstream repository is used unmodified. Two engineering adaptations are
applied in-process:

* the deformable-attention CUDA op is dispatched to the repository's own
  PyTorch implementation when the compiled extension is unavailable;
* the author-specific BERT path in ``config_cfg.py`` is replaced by a portable
  model id or local snapshot path.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class AerialVGPrediction:
    sample_id: str | None
    instruction: str
    instruction_used: str
    instruction_modified: bool
    image_size_wh: tuple[int, int]
    input_size_chw: tuple[int, int, int]
    boxes_xyxy: np.ndarray          # [K, 4] in original-image pixels
    boxes_cxcywh_norm: np.ndarray   # [K, 4] normalized cxcywh
    scores: np.ndarray              # [K]
    query_ids: np.ndarray           # [K]
    latency_ms: float
    peak_gpu_mb: float | None

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("boxes_xyxy", "boxes_cxcywh_norm", "scores", "query_ids"):
            data[key] = np.asarray(data[key]).tolist()
        return data


class _TorchDeformableFallback:
    """Dispatch the custom op to the repo's pure-PyTorch implementation."""

    @staticmethod
    def apply(value, shapes, start, locations, weights, step):
        from model.AerialVG import ms_deform_attn  # noqa: PLC0415

        return ms_deform_attn.multi_scale_deformable_attn_pytorch(
            value, shapes, locations, weights
        )


def _ensure_repo_on_path(repo: Path) -> None:
    repo = str(repo.resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)


def resolve_bert_model(bert_model: str) -> str:
    """Prefer a cached local snapshot when ``bert_base_uncased`` is requested."""
    if Path(bert_model).exists():
        return bert_model
    cache = Path.home() / ".cache/huggingface/hub/models--bert-base-uncased/snapshots"
    if cache.exists():
        snapshots = sorted(p for p in cache.iterdir() if p.is_dir())
        if snapshots:
            return str(snapshots[-1])
    return bert_model


class AerialVGAdapter:
    """Frozen official AerialVG model with a GT-free inference API."""

    def __init__(
        self,
        repo: str | Path,
        checkpoint: str | Path,
        bert_model: str = "bert-base-uncased",
        device: str = "cuda:0",
        short_side: int = 800,
        max_size: int = 1333,
        strict: bool = True,
        terminal_punctuation_workaround: bool = False,
    ) -> None:
        self.repo = Path(repo).resolve()
        self.checkpoint = Path(checkpoint).resolve()
        self.device = torch.device(device)
        self.short_side = short_side
        self.max_size = max_size
        self.strict = strict
        # Upstream bertwarper crashes when the caption has neither "." nor "?"
        # (empty special-token mask list). This opt-in appends a single period
        # and is recorded per prediction for audit.
        self.terminal_punctuation_workaround = terminal_punctuation_workaround

        if not self.repo.exists():
            raise FileNotFoundError(f"AerialVG repo not found: {self.repo}")
        if not self.checkpoint.exists():
            raise FileNotFoundError(f"AerialVG checkpoint not found: {self.checkpoint}")

        _ensure_repo_on_path(self.repo)

        from model.AerialVG import ms_deform_attn  # noqa: PLC0415
        from util.slconfig import SLConfig  # noqa: PLC0415
        from util.utils import clean_state_dict  # noqa: PLC0415
        from model import build_model  # noqa: PLC0415

        ms_deform_attn.MultiScaleDeformableAttnFunction = _TorchDeformableFallback

        args = SLConfig.fromfile(str(self.repo / "config/config_cfg.py"))
        args.text_encoder_type = resolve_bert_model(bert_model)
        args.device = str(self.device)

        self.model = build_model(args)
        with torch.serialization.safe_globals([argparse.Namespace]):
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        load_result = self.model.load_state_dict(
            clean_state_dict(state["model"]), strict=strict
        )
        self.load_result = {
            "missing_keys": list(load_result.missing_keys),
            "unexpected_keys": list(load_result.unexpected_keys),
        }
        if strict and (self.load_result["missing_keys"] or self.load_result["unexpected_keys"]):
            raise RuntimeError(f"Non-empty load result under strict=True: {self.load_result}")

        self.model.to(self.device).eval().requires_grad_(False)
        self.bert_model = args.text_encoder_type

        import datasets.transforms as T  # noqa: PLC0415

        self._transform = T.Compose(
            [
                T.RandomResize([short_side], max_size=max_size),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    # ------------------------------------------------------------------ #
    # GT-free inference API. Never add ground-truth arguments here.
    # ------------------------------------------------------------------ #
    def predict(
        self,
        image: Image.Image,
        instruction: str,
        sample_id: str | None = None,
        topk: int = 5,
        measure_memory: bool = False,
    ) -> AerialVGPrediction:
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")
        image = image.convert("RGB")
        width, height = image.size

        tensor, _ = self._transform(image, None)
        tensor = tensor.to(self.device)
        # Official eval.py passes the annotation caption verbatim. Do not
        # lowercase or append punctuation: a doubled period changes the output.
        caption = instruction
        modified = False
        if self.terminal_punctuation_workaround and not caption.rstrip().endswith((".", "?")):
            caption = caption.rstrip() + "."
            modified = True

        if measure_memory and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(self.device)

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(tensor[None], captions=[caption])
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        latency_ms = (time.perf_counter() - started) * 1000.0

        logits = outputs["pred_logits"][0]          # [nq, 256]
        boxes = outputs["pred_boxes"][0]            # [nq, 4] cxcywh normalized
        text_mask = outputs["text_mask"][0].bool()  # [256]
        if not torch.isfinite(logits[:, text_mask]).all() or not torch.isfinite(boxes).all():
            raise FloatingPointError("AerialVG produced non-finite logits/boxes")

        scores = logits[:, text_mask].sigmoid().amax(dim=-1)
        k = min(topk, scores.numel())
        top_scores, top_ids = scores.topk(k)
        order = top_scores.argsort(descending=True)
        top_ids = top_ids[order]
        top_scores = top_scores[order]

        boxes_norm = boxes[top_ids].detach().cpu().numpy()
        xyxy = np.empty_like(boxes_norm)
        xyxy[:, 0] = (boxes_norm[:, 0] - boxes_norm[:, 2] / 2) * width
        xyxy[:, 1] = (boxes_norm[:, 1] - boxes_norm[:, 3] / 2) * height
        xyxy[:, 2] = (boxes_norm[:, 0] + boxes_norm[:, 2] / 2) * width
        xyxy[:, 3] = (boxes_norm[:, 1] + boxes_norm[:, 3] / 2) * height

        peak_gpu_mb = None
        if measure_memory and torch.cuda.is_available():
            peak_gpu_mb = round(
                torch.cuda.max_memory_allocated(self.device) / (1024**2), 2
            )

        return AerialVGPrediction(
            sample_id=sample_id,
            instruction=instruction,
            instruction_used=caption,
            instruction_modified=modified,
            image_size_wh=(width, height),
            input_size_chw=tuple(int(v) for v in tensor.shape),
            boxes_xyxy=xyxy,
            boxes_cxcywh_norm=boxes_norm,
            scores=top_scores.detach().cpu().numpy(),
            query_ids=top_ids.detach().cpu().numpy(),
            latency_ms=round(latency_ms, 3),
            peak_gpu_mb=peak_gpu_mb,
        )

    def predict_raw(
        self, image: Image.Image, instruction: str
    ) -> dict[str, torch.Tensor]:
        """Raw outputs for diagnostics/feature-level experiments (no GT either)."""
        image = image.convert("RGB")
        tensor, _ = self._transform(image, None)
        tensor = tensor.to(self.device)
        caption = instruction
        with torch.inference_mode():
            outputs = self.model(tensor[None], captions=[caption])
        return {
            "pred_logits": outputs["pred_logits"][0].detach().cpu(),
            "pred_boxes": outputs["pred_boxes"][0].detach().cpu(),
            "text_mask": outputs["text_mask"][0].detach().cpu(),
            "input_size_chw": torch.tensor(tensor.shape),
        }
