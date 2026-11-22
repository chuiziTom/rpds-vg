"""Unit tests for box conversion and official top-k metrics."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.evaluation.metrics import (  # noqa: E402
    box_iou,
    cxcywh_to_xyxy,
    normalize_xyxy_pixels,
    topk_metrics,
)


class TestBoxConversion(unittest.TestCase):
    def test_numpy_cxcywh_to_xyxy(self):
        boxes = np.array([[0.5, 0.5, 0.2, 0.4]], dtype=np.float32)
        expected = np.array([[0.4, 0.3, 0.6, 0.7]], dtype=np.float32)
        np.testing.assert_allclose(cxcywh_to_xyxy(boxes), expected, atol=1e-6)

    def test_torch_cxcywh_to_xyxy(self):
        boxes = torch.tensor([[0.5, 0.5, 0.2, 0.4]])
        expected = torch.tensor([[0.4, 0.3, 0.6, 0.7]])
        torch.testing.assert_close(cxcywh_to_xyxy(boxes), expected)


class TestAnnotationNormalization(unittest.TestCase):
    def test_absolute_pixel_xyxy_to_normalized_cxcywh(self):
        # 1000x500 image; pixel box (100,50)-(300,250)
        result = normalize_xyxy_pixels([100, 50, 300, 250], width=1000, height=500)
        np.testing.assert_allclose(result, [0.2, 0.3, 0.2, 0.4], atol=1e-6)

    def test_already_normalized_xyxy_is_not_rescaled(self):
        result = normalize_xyxy_pixels([0.1, 0.1, 0.3, 0.5], width=1000, height=500)
        np.testing.assert_allclose(result, [0.2, 0.3, 0.2, 0.4], atol=1e-6)


class TestIoU(unittest.TestCase):
    def test_identical(self):
        boxes = np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
        self.assertAlmostEqual(float(box_iou(boxes, boxes)[0, 0]), 1.0, places=5)

    def test_disjoint(self):
        a = np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
        b = np.array([[2.0, 2.0, 3.0, 3.0]], dtype=np.float32)
        self.assertEqual(float(box_iou(a, b)[0, 0]), 0.0)

    def test_half_overlap(self):
        a = np.array([[0.0, 0.0, 2.0, 2.0]], dtype=np.float32)
        b = np.array([[1.0, 0.0, 3.0, 2.0]], dtype=np.float32)
        # intersection 2, union 6 -> 1/3
        self.assertAlmostEqual(float(box_iou(a, b)[0, 0]), 1 / 3, places=5)


class TestOfficialTopK(unittest.TestCase):
    def test_perfect_first_prediction(self):
        gt = np.array([0.5, 0.5, 0.2, 0.2], dtype=np.float32)
        result = topk_metrics(gt[None, :], gt, topk=5, iou_threshold=0.5)
        self.assertTrue(result.top1_acc)
        self.assertTrue(result.topk_acc)
        self.assertAlmostEqual(result.top1_iou, 1.0, places=5)

    def test_rank0_wrong_but_topk_correct(self):
        gt = np.array([0.5, 0.5, 0.2, 0.2], dtype=np.float32)
        preds = np.array(
            [
                [0.1, 0.1, 0.05, 0.05],  # rank 0, far away
                [0.5, 0.5, 0.2, 0.2],    # rank 1, perfect
            ],
            dtype=np.float32,
        )
        result = topk_metrics(preds, gt, topk=5, iou_threshold=0.5)
        self.assertFalse(result.top1_acc)
        self.assertTrue(result.topk_acc)

    def test_no_predictions(self):
        gt = np.array([0.5, 0.5, 0.2, 0.2], dtype=np.float32)
        result = topk_metrics(np.zeros((0, 4), dtype=np.float32), gt, topk=5)
        self.assertFalse(result.top1_acc)
        self.assertFalse(result.topk_acc)


if __name__ == "__main__":
    unittest.main()
