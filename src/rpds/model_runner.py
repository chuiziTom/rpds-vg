"""AerialVG inference wrapper used by every R0.1 script.

* loads the official checkpoint once,
* applies the official ``test`` preprocessing,
* runs strictly single-sample (batch = 1) inference on one visible GPU,
* optionally installs the attention instrumentation.

The wrapper never receives ground truth.
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, Optional

import torch

from .common import (PROJECT_ROOT, add_aerialvg_to_path, install_msdeformattn_python_fallback,
                     resolve)


class AerialVGRunner:
    def __init__(self, cfg: dict, device: Optional[str] = None, mem_fraction: Optional[float] = None,
                 verbose: bool = True):
        self.cfg = cfg
        self.verbose = verbose
        add_aerialvg_to_path(cfg)
        self.op_is_native = install_msdeformattn_python_fallback()

        import torch as _torch

        dev = device or cfg["runtime"]["device"]
        self.device = _torch.device(dev)
        if self.device.type == "cuda":
            # hard cap so we can never disturb the co-running job on this GPU
            frac = float(mem_fraction if mem_fraction is not None
                         else cfg["runtime"].get("gpu_memory_fraction", 0.35))
            _torch.cuda.set_per_process_memory_fraction(frac, self.device)
            if verbose:
                free, total = _torch.cuda.mem_get_info(self.device)
                print(f"[runner] device={self.device} free={free/2**30:.1f}GiB "
                      f"total={total/2**30:.1f}GiB mem_fraction={frac}")

        self.model = self._build()
        self.transform = None

    # ---- construction ---------------------------------------------------- #
    def _build(self):
        from util.slconfig import SLConfig
        from model import build_model
        from util.utils import clean_state_dict

        repo = resolve(self.cfg["paths"]["aerialvg_repo"])
        ckpt = resolve(self.cfg["paths"]["checkpoint"])
        cfg = SLConfig.fromfile(str(repo / "config" / "config_cfg.py"))
        ns = argparse.Namespace(**cfg._cfg_dict.to_dict())

        bert_root = os.path.expanduser(self.cfg["paths"]["bert_dir"])
        if os.path.isdir(bert_root) and not os.path.exists(os.path.join(bert_root, "config.json")):
            ns.text_encoder_type = os.path.join(bert_root, sorted(os.listdir(bert_root))[0])
        else:
            ns.text_encoder_type = bert_root

        if self.verbose:
            print(f"[runner] text_encoder_type={ns.text_encoder_type}")
        model = build_model(ns)
        ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        res = model.load_state_dict(clean_state_dict(ck["model"]), strict=False)
        if self.verbose:
            print(f"[runner] checkpoint loaded: missing={len(res.missing_keys)} "
                  f"unexpected={len(res.unexpected_keys)}")
        assert not res.unexpected_keys, res.unexpected_keys[:5]
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model = model.to(self.device)
        self.ns = ns
        self.tokenizer = model.tokenizer
        return model

    # ---- preprocessing --------------------------------------------------- #
    def _tf(self):
        if self.transform is None:
            from datasets.odvg import make_coco_transforms

            self.transform = make_coco_transforms("test")
        return self.transform

    def preprocess(self, image_path: str) -> torch.Tensor:
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        x, _ = self._tf()(img, {})
        return x

    # ---- inference ------------------------------------------------------- #
    @torch.no_grad()
    def infer(self, image_path: str, caption: str, instrumentation=None) -> Dict:
        """Run one sample.  ``instrumentation`` is an AttentionInstrumentation or None."""
        from util.misc import NestedTensor

        t0 = time.time()
        x = self.preprocess(image_path)
        samples = NestedTensor(
            x[None].to(self.device),
            torch.zeros(1, x.shape[1], x.shape[2], dtype=torch.bool, device=self.device),
        )
        if instrumentation is not None:
            with instrumentation:
                out = self.model(samples, captions=[caption])
        else:
            out = self.model(samples, captions=[caption])
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        lat = (time.time() - t0) * 1000.0
        logits = out["pred_logits"][0].float().cpu()
        boxes = out["pred_boxes"][0].float().cpu()
        return {
            "scores": logits.sigmoid().max(dim=-1).values,
            "logits": logits,
            "boxes": boxes,
            "latency_ms": lat,
            "input_hw": (int(x.shape[1]), int(x.shape[2])),
        }

    def reset_peak_memory(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_mb(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return torch.cuda.max_memory_allocated(self.device) / 2 ** 20
