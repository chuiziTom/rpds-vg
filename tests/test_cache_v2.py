"""v2 cache invalidation tests."""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.perception.instance_cache import (  # noqa: E402
    CACHE_FORMAT_VERSION,
    detector_key,
    parser_key,
    pipeline_key,
    role_assignment_key,
)


class TestCacheV2(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))

    def test_format_is_v2(self):
        self.assertEqual(CACHE_FORMAT_VERSION, "rpds-cache-v2")

    def test_parser_version_changes_key(self):
        old = parser_key("Find the red car.", "rule", None, None, "rule-v1")
        new = parser_key("Find the red car.", "rule", None, None, "rule-v2")
        self.assertNotEqual(old, new)

    def test_detector_algorithm_version_changes_key(self):
        params = dict(
            prompt="red car.",
            model_id="IDEA-Research/grounding-dino-tiny",
            revision="abc",
            box_threshold=0.25,
            text_threshold=0.2,
            nms_iou_threshold=0.5,
            max_instances=100,
        )
        old = detector_key(self.image, algorithm_version="gdino-v1", **params)
        new = detector_key(self.image, algorithm_version="gdino-v2", **params)
        self.assertNotEqual(old, new)

    def test_role_key_sensitive_to_config_and_revisions(self):
        base = role_assignment_key(
            self.image,
            "Find the red car.",
            "rule-v2",
            "det-rev",
            None,
            "sam-rev",
            {"target_min_score": 0.2, "anchor_min_score": 0.15},
        )
        changed_config = role_assignment_key(
            self.image,
            "Find the red car.",
            "rule-v2",
            "det-rev",
            None,
            "sam-rev",
            {"target_min_score": 0.3, "anchor_min_score": 0.15},
        )
        changed_siglip = role_assignment_key(
            self.image,
            "Find the red car.",
            "rule-v2",
            "det-rev",
            "siglip-rev",
            "sam-rev",
            {"target_min_score": 0.2, "anchor_min_score": 0.15},
        )
        changed_parser = role_assignment_key(
            self.image,
            "Find the red car.",
            "rule-v3",
            "det-rev",
            None,
            "sam-rev",
            {"target_min_score": 0.2, "anchor_min_score": 0.15},
        )
        self.assertNotEqual(base, changed_config)
        self.assertNotEqual(base, changed_siglip)
        self.assertNotEqual(base, changed_parser)

    def test_pipeline_key_sensitive(self):
        self.assertNotEqual(
            pipeline_key({"role_config": {"a": 1}}),
            pipeline_key({"role_config": {"a": 2}}),
        )


if __name__ == "__main__":
    unittest.main()
