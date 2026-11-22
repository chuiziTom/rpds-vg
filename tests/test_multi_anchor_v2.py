"""Regression tests for multi-anchor relation attachment (v2 Phase 0)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.language.rule_parser import parse_instruction  # noqa: E402


class TestMultiAnchorV2(unittest.TestCase):
    def test_left_and_above_are_not_duplicated(self):
        parsed = parse_instruction(
            "Find the red car left of the black car and above the white bus."
        )
        self.assertEqual(parsed.parse_status, "ok")
        self.assertEqual(len(parsed.anchors), 2)
        black_car, white_bus = parsed.anchors
        self.assertEqual(black_car.target_relative_to_anchor, "left")
        self.assertEqual(black_car.relation_to_target, "right")
        self.assertEqual(white_bus.target_relative_to_anchor, "above")
        self.assertEqual(white_bus.relation_to_target, "below")
        # Each relation phrase belongs to exactly one anchor.
        self.assertEqual(black_car.relation_attachment, "pre")
        self.assertEqual(white_bus.relation_attachment, "pre")
        self.assertNotEqual(black_car.relation_text, white_bus.relation_text)

    def test_left_and_below(self):
        parsed = parse_instruction(
            "Find the red car to the left of the black car and below the white bus."
        )
        self.assertEqual(parsed.anchors[0].target_relative_to_anchor, "left")
        self.assertEqual(parsed.anchors[1].target_relative_to_anchor, "below")

    def test_consecutive_post_modifiers(self):
        parsed = parse_instruction(
            "A white sedan was parked in the parking lot. "
            "There was a white SUV above it and a silver SUV below it."
        )
        self.assertEqual(len(parsed.anchors), 2)
        self.assertEqual(parsed.anchors[0].relation_to_target, "above")
        self.assertEqual(parsed.anchors[1].relation_to_target, "below")
        self.assertEqual(parsed.anchors[0].relation_attachment, "post")
        self.assertEqual(parsed.anchors[1].relation_attachment, "post")

    def test_three_anchors(self):
        parsed = parse_instruction(
            "A white sedan was parked in the lot, with a black SUV above it, "
            "a silver SUV below it and a red bus on the left."
        )
        self.assertEqual(len(parsed.anchors), 3)
        self.assertEqual(
            [a.relation_to_target for a in parsed.anchors],
            ["above", "below", "left"],
        )

    def test_coordinated_pre_modifier(self):
        parsed = parse_instruction(
            "A white sedan was parked in the lot, with a black SUV above it "
            "and below the white bus."
        )
        self.assertEqual(len(parsed.anchors), 2)
        self.assertEqual(parsed.anchors[0].relation_to_target, "above")
        self.assertEqual(parsed.anchors[1].target_relative_to_anchor, "below")
        self.assertEqual(parsed.anchors[1].relation_attachment, "pre")

    def test_front_is_marked_geometry_unsupported(self):
        parsed = parse_instruction(
            "A red car is parked in front of a black car."
        )
        self.assertEqual(parsed.anchors[0].relation_to_target, "behind")
        self.assertEqual(parsed.anchors[0].target_relative_to_anchor, "front")
        self.assertFalse(parsed.anchors[0].relation_geometry_supported)

    def test_nearest_is_parsed(self):
        parsed = parse_instruction(
            "A red car is nearest to a black car."
        )
        self.assertEqual(parsed.anchors[0].relation_to_target, "nearest")
        self.assertTrue(parsed.anchors[0].relation_geometry_supported)

    def test_prefix_keeps_attribute_conflicting_anchor(self):
        parsed = parse_instruction(
            "Object:a white sedan<at the top left>[A black SUV is parked on "
            "the road, a silver sedan at the bottom right.]"
        )
        self.assertEqual(parsed.parser, "rule_prefix")
        self.assertEqual(parsed.target.attributes, ["white"])
        phrases = [a.phrase.lower() for a in parsed.anchors]
        self.assertTrue(any("black suv" in p for p in phrases))
        self.assertTrue(any("silver sedan" in p for p in phrases))
        self.assertEqual(parsed.parser_version, "rule-prefix-v2")


if __name__ == "__main__":
    unittest.main()
