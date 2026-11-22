"""Enforce the GT-isolation contract at the API level.

Ground truth may only appear after predictions exist. These tests fail if a
future change adds a GT-like argument to the inference entry points.
"""
import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.evaluation.metrics import topk_metrics  # noqa: E402
from rpds.grounding.aerialvg_adapter import AerialVGAdapter  # noqa: E402

FORBIDDEN_TOKENS = ("gt", "ground_truth", "target", "anchor", "label", "mask", "box")
ALLOWED_NAMES = {"self", "image", "instruction", "sample_id", "topk", "measure_memory"}


class TestInferenceSignature(unittest.TestCase):
    def test_predict_signature_is_gt_free(self):
        params = inspect.signature(AerialVGAdapter.predict).parameters
        names = set(params)
        self.assertEqual(names, ALLOWED_NAMES)
        self.assertFalse(
            any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()),
            "predict must not accept **kwargs, which could smuggle GT",
        )
        for name in names - {"self"}:
            lowered = name.lower()
            self.assertFalse(
                any(token in lowered for token in FORBIDDEN_TOKENS),
                f"forbidden GT-like parameter: {name}",
            )

    def test_predict_raw_signature_is_gt_free(self):
        params = set(inspect.signature(AerialVGAdapter.predict_raw).parameters)
        self.assertEqual(params, {"self", "image", "instruction"})


class TestEvaluationSeparation(unittest.TestCase):
    def test_metrics_require_separate_prediction_and_gt(self):
        params = inspect.signature(topk_metrics).parameters
        self.assertIn("pred_boxes_cxcywh_norm", params)
        self.assertIn("gt_box_cxcywh_norm", params)
        # Predictions must not be optional; evaluation cannot silently invent GT.
        self.assertIs(params["pred_boxes_cxcywh_norm"].default, inspect.Parameter.empty)
        self.assertIs(params["gt_box_cxcywh_norm"].default, inspect.Parameter.empty)


if __name__ == "__main__":
    unittest.main()
