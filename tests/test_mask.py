"""Mask tests: overlap priority, soft weights, random area matching."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.relation.role_assignment import InstanceRole  # noqa: E402
from rpds.suppression.common import MaskInstance  # noqa: E402
from rpds.suppression.hard_mask import apply_hard_mask  # noqa: E402
from rpds.suppression.random_mask import area_matched_random_mask  # noqa: E402
from rpds.suppression.soft_mask import (  # noqa: E402
    apply_soft_mask,
    build_weight_map,
    weights_from_roles,
)


class TestHardMask(unittest.TestCase):
    def setUp(self):
        self.image = np.full((4, 4, 3), 5, dtype=np.uint8)
        left = np.zeros((4, 4), dtype=bool)
        left[:, :2] = True
        everything = np.ones((4, 4), dtype=bool)
        self.instances = [
            MaskInstance(1, left),
            MaskInstance(2, everything),
        ]

    def test_protected_target_wins_over_distractor_overlap(self):
        output, stats = apply_hard_mask(self.image, self.instances, keep_ids={1}, fill_value=9)
        self.assertTrue((output[:, :2] == 5).all())
        self.assertTrue((output[:, 2:] == 9).all())
        self.assertEqual(stats["suppressed_instances"], 1)

    def test_no_keep_suppresses_all_detected(self):
        output, _ = apply_hard_mask(self.image, self.instances, keep_ids=set(), fill_value=9)
        self.assertTrue((output == 9).all())

    def test_empty_instances_is_noop(self):
        output, stats = apply_hard_mask(self.image, [], keep_ids={1}, fill_value=9)
        np.testing.assert_array_equal(output, self.image)
        self.assertEqual(stats["suppressed_pixels"], 0)


class TestSoftMask(unittest.TestCase):
    def test_weight_zero_uses_neutral(self):
        image = np.full((4, 4, 3), 100, dtype=np.uint8)
        mask = np.ones((4, 4), dtype=bool)
        output, weight, _ = apply_soft_mask(
            image, [MaskInstance(1, mask)], {1: 0.0}, set(), neutral_mode="gray"
        )
        self.assertTrue((output == 127).all())
        self.assertTrue((weight == 0.0).all())

    def test_weight_one_keeps_original(self):
        image = np.full((4, 4, 3), 100, dtype=np.uint8)
        mask = np.ones((4, 4), dtype=bool)
        output, _, _ = apply_soft_mask(
            image, [MaskInstance(1, mask)], {1: 1.0}, set(), neutral_mode="gray"
        )
        np.testing.assert_array_equal(output, image)

    def test_protection_overrides_overlapping_distractor(self):
        image = np.full((4, 4, 3), 100, dtype=np.uint8)
        left = np.zeros((4, 4), dtype=bool)
        left[:, :2] = True
        everything = np.ones((4, 4), dtype=bool)
        output, _, _ = apply_soft_mask(
            image,
            [MaskInstance(1, left), MaskInstance(2, everything)],
            {1: 1.0, 2: 0.0},
            protect_ids={1},
            neutral_mode="gray",
        )
        self.assertTrue((output[:, :2] == 100).all())
        self.assertTrue((output[:, 2:] == 127).all())

    def test_build_weight_map(self):
        left = np.zeros((4, 4), dtype=bool)
        left[:, :2] = True
        weight = build_weight_map(
            (4, 4), [MaskInstance(1, left)], {1: 0.3}, protect_ids=set()
        )
        self.assertAlmostEqual(float(weight[:, :2].mean()), 0.3)
        self.assertAlmostEqual(float(weight[:, 2:].mean()), 1.0)


class TestWeightsFromRoles(unittest.TestCase):
    def test_role_weights_and_protection(self):
        roles = [
            InstanceRole(1, 0.9, 0.0, 0.0, 0.0, 0.1, ["target_candidate"]),
            InstanceRole(2, 0.0, 0.9, 0.0, 0.0, 0.1, ["anchor_candidate"]),
            InstanceRole(3, 0.0, 0.0, 0.0, 0.8, 0.2, ["distractor"]),
            InstanceRole(4, 0.0, 0.0, 0.0, 0.0, 0.9, ["uncertain"]),
        ]
        weights, protect = weights_from_roles(roles)
        self.assertEqual(weights[1], 1.0)
        self.assertEqual(weights[2], 1.0)
        self.assertEqual(weights[3], 0.2)
        self.assertEqual(weights[4], 0.7)
        self.assertEqual(protect, {1, 2})


class TestRandomMask(unittest.TestCase):
    def test_area_matching_and_determinism(self):
        first = area_matched_random_mask(100, 100, 1000, seed=7)
        second = area_matched_random_mask(100, 100, 1000, seed=7)
        self.assertEqual(first.area_pixels, second.area_pixels)
        np.testing.assert_array_equal(first.mask, second.mask)
        self.assertLessEqual(abs(first.area_pixels - 1000), 100)

    def test_zero_area(self):
        result = area_matched_random_mask(10, 10, 0, seed=1)
        self.assertEqual(result.area_pixels, 0)
        self.assertFalse(result.mask.any())


if __name__ == "__main__":
    unittest.main()
