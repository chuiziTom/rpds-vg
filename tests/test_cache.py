"""Cache key and round-trip tests."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.perception.instance_cache import (  # noqa: E402
    JsonCache,
    detector_key,
    image_hash,
    parser_key,
)


class TestCache(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))
        self.params = dict(
            prompt="red car. black car.",
            model_id="IDEA-Research/grounding-dino-tiny",
            revision="abc",
            box_threshold=0.25,
            text_threshold=0.2,
            nms_iou_threshold=0.5,
            max_instances=100,
        )

    def test_image_hash_changes_with_pixels(self):
        other = Image.fromarray(np.ones((8, 8, 3), dtype=np.uint8))
        self.assertNotEqual(image_hash(self.image), image_hash(other))

    def test_detector_key_sensitive_to_each_component(self):
        base = detector_key(self.image, **self.params)
        self.assertEqual(base, detector_key(self.image, **self.params))
        changed = dict(self.params, prompt="blue car.")
        self.assertNotEqual(base, detector_key(self.image, **changed))
        changed = dict(self.params, box_threshold=0.3)
        self.assertNotEqual(base, detector_key(self.image, **changed))
        changed = dict(self.params, revision="def")
        self.assertNotEqual(base, detector_key(self.image, **changed))

    def test_parser_key(self):
        first = parser_key("Find the red car.", "rule", None, None)
        second = parser_key("Find the blue car.", "rule", None, None)
        self.assertNotEqual(first, second)

    def test_round_trip_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = JsonCache(tmp, "detector")
            key = detector_key(self.image, **self.params)
            self.assertIsNone(cache.get(key))
            path = cache.set(key, {"instances": [1, 2, 3]})
            self.assertEqual(cache.get(key), {"instances": [1, 2, 3]})
            path.write_text("{not json")
            self.assertIsNone(cache.get(key))


if __name__ == "__main__":
    unittest.main()
