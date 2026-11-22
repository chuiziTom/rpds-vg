"""Geometry tests: image coordinates, tolerance, and relation matching."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.relation.geometry import (  # noqa: E402
    box_center,
    nearest_instance,
    normalized_distance,
    relation_matches,
    relation_score,
    relative_relations,
)


class TestGeometry(unittest.TestCase):
    def test_box_center(self):
        self.assertEqual(box_center([0, 0, 10, 20]), (5.0, 10.0))

    def test_right_and_left(self):
        ref = [0, 0, 10, 10]
        right = [20, 0, 30, 10]
        left = [-20, 0, -10, 10]
        self.assertEqual(relative_relations(right, ref), {"right"})
        self.assertEqual(relative_relations(left, ref), {"left"})

    def test_below_and_above_in_image_coordinates(self):
        ref = [0, 0, 10, 10]
        below = [0, 20, 10, 30]
        above = [0, -20, 10, -10]
        self.assertEqual(relative_relations(below, ref), {"below"})
        self.assertEqual(relative_relations(above, ref), {"above"})

    def test_lower_right_includes_components(self):
        ref = [0, 0, 10, 10]
        box = [20, 20, 30, 30]
        self.assertEqual(
            relative_relations(box, ref), {"lower_right", "right", "below"}
        )

    def test_center(self):
        self.assertEqual(relative_relations([0, 0, 10, 10], [0, 0, 10, 10]), {"center"})

    def test_tolerance_absorbs_small_offset(self):
        ref = [0, 0, 10, 10]
        slightly_right = [3, 0, 13, 10]
        self.assertEqual(relative_relations(slightly_right, ref, tolerance=0.5), {"center"})
        self.assertEqual(relative_relations(slightly_right, ref, tolerance=0.1), {"right"})

    def test_relation_matches_components(self):
        self.assertTrue(relation_matches({"lower_right", "right", "below"}, "left") is False)
        self.assertTrue(relation_matches({"lower_right", "right", "below"}, "right"))
        self.assertTrue(relation_matches({"upper_left", "left", "above"}, "left"))
        self.assertFalse(relation_matches({"left"}, "above"))

    def test_relation_score(self):
        self.assertEqual(relation_score({"left"}, "left"), 1.0)
        self.assertEqual(relation_score({"upper_left", "left", "above"}, "left"), 1.0)
        self.assertEqual(relation_score({"upper_left", "above"}, "left"), 0.75)
        self.assertEqual(relation_score({"right"}, "left"), 0.0)

    def test_normalized_distance(self):
        # image diagonal 10 (6-8-10 triangle)
        d = normalized_distance([0, 0, 0, 0], [6, 8, 6, 8], 6, 8)
        self.assertAlmostEqual(d, 1.0, places=5)

    def test_nearest_instance(self):
        boxes = [[0, 0, 10, 10], [100, 100, 110, 110], [20, 0, 30, 10]]
        self.assertEqual(nearest_instance(boxes, [5, 5, 15, 15], 200, 200), 0)


if __name__ == "__main__":
    unittest.main()
