"""Non-model perception utilities: prompts, categories, NMS."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.language.rule_parser import parse_instruction  # noqa: E402
from rpds.perception.grounding_dino import (  # noqa: E402
    DetectedInstance,
    build_prompts,
    category_from_phrase,
    nms_numpy,
)


class TestPrompts(unittest.TestCase):
    def test_prompt_includes_target_anchor_and_vocabulary(self):
        parsed = parse_instruction("Find the red car to the left of the black car.")
        prompt, phrases = build_prompts(parsed, ["car", "bus", "tree"])
        self.assertTrue(prompt.endswith("."))
        self.assertIn("red car", phrases)
        self.assertIn("black car", phrases)
        self.assertIn("car", phrases)
        self.assertIn("bus", phrases)
        # Deduplicate while preserving order.
        self.assertEqual(len(phrases), len(set(phrases)))
        self.assertLess(phrases.index("red car"), phrases.index("black car"))

    def test_no_instruction_uses_vocabulary(self):
        prompt, phrases = build_prompts(None, ["car", "tree"])
        self.assertEqual(prompt, "car. tree.")
        self.assertEqual(phrases, ["car", "tree"])

    def test_empty_vocabulary_raises(self):
        with self.assertRaises(ValueError):
            build_prompts(None, [])


class TestCategories(unittest.TestCase):
    def test_category_mapping(self):
        self.assertEqual(category_from_phrase("a red suv"), "suv")
        self.assertEqual(category_from_phrase("white sedan"), "car")
        self.assertEqual(category_from_phrase("blue pickup truck"), "truck")
        self.assertEqual(category_from_phrase("person"), "person")

    def test_unknown_phrase_falls_back_to_last_word(self):
        self.assertEqual(category_from_phrase("a strange object"), "object")


class TestNMS(unittest.TestCase):
    def test_overlapping_boxes_are_suppressed(self):
        boxes = np.array(
            [[0, 0, 100, 100], [5, 5, 105, 105], [200, 200, 300, 300]],
            dtype=np.float32,
        )
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        keep = nms_numpy(boxes, scores, iou_threshold=0.5)
        self.assertEqual(keep, [0, 2])

    def test_disjoint_boxes_survive(self):
        boxes = np.array(
            [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]],
            dtype=np.float32,
        )
        scores = np.array([0.5, 0.6, 0.7], dtype=np.float32)
        self.assertEqual(nms_numpy(boxes, scores, 0.5), [2, 1, 0])

    def test_empty(self):
        self.assertEqual(nms_numpy(np.zeros((0, 4)), np.zeros((0,)), 0.5), [])


class TestInstanceSerialization(unittest.TestCase):
    def test_to_dict(self):
        instance = DetectedInstance(1, "car", [1.234, 2.345, 3.456, 4.567], 0.8123, "red car", {"red car": 0.8123})
        payload = instance.to_dict()
        self.assertEqual(payload["category"], "car")
        self.assertEqual(payload["bbox"], [1.23, 2.35, 3.46, 4.57])
        self.assertAlmostEqual(payload["detection_confidence"], 0.8123)


if __name__ == "__main__":
    unittest.main()
