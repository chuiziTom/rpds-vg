"""Rule-parser tests on real AerialVG caption templates."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.language.rule_parser import parse_instruction  # noqa: E402


class TestRuleParser(unittest.TestCase):
    def test_canonical_left_of(self):
        parsed = parse_instruction("Find the red car to the left of the black car.")
        self.assertEqual(parsed.parse_status, "ok")
        self.assertEqual(parsed.target.category, "car")
        self.assertIn("red", parsed.target.attributes)
        self.assertEqual(len(parsed.anchors), 1)
        anchor = parsed.anchors[0]
        self.assertIn("black", anchor.attributes)
        # target is left of anchor -> anchor is right of target
        self.assertEqual(anchor.target_relative_to_anchor, "left")
        self.assertEqual(anchor.relation_to_target, "right")

    def test_above_and_below(self):
        text = (
            "A white sedan was parked in the parking lot. "
            "There was a white SUV above it and a silver SUV below it."
        )
        parsed = parse_instruction(text)
        self.assertEqual(parsed.parse_status, "ok")
        self.assertEqual(parsed.target.category, "car")
        self.assertIn("white", parsed.target.attributes)
        self.assertEqual(len(parsed.anchors), 2)
        self.assertEqual(parsed.anchors[0].relation_to_target, "above")
        self.assertEqual(parsed.anchors[1].relation_to_target, "below")
        self.assertTrue(any(c.category == "parking lot" for c in parsed.context))

    def test_context_relation_does_not_leak_onto_anchor(self):
        text = (
            "A red SUV is parked in front of a residential building, "
            "a white SUV on the left."
        )
        parsed = parse_instruction(text)
        self.assertEqual(parsed.target.category, "suv")
        self.assertEqual(len(parsed.anchors), 1)
        # The "in front of" belongs to the target/building, not to the anchor.
        self.assertEqual(parsed.anchors[0].relation_to_target, "left")
        self.assertTrue(any(c.category == "building" for c in parsed.context))

    def test_diagonal_relation(self):
        text = (
            "This is a grey sedan parked on an empty ground, "
            "with a silver van at the top right."
        )
        parsed = parse_instruction(text)
        self.assertEqual(parsed.target.category, "car")
        self.assertEqual(parsed.anchors[0].relation_to_target, "upper_right")

    def test_bottom_left_relation(self):
        text = (
            "A blue truck is parked on the right side of the road,"
            "with a red truck at the bottom left it."
        )
        parsed = parse_instruction(text)
        self.assertEqual(parsed.target.category, "truck")
        self.assertEqual(parsed.anchors[0].relation_to_target, "lower_left")

    def test_no_anchor(self):
        parsed = parse_instruction("Find the red car.")
        self.assertEqual(parsed.parse_status, "no_anchor")
        self.assertEqual(parsed.target.category, "car")
        self.assertEqual(parsed.anchors, [])

    def test_unparsed(self):
        parsed = parse_instruction("Locate the object in the scene.")
        self.assertEqual(parsed.parse_status, "unparsed")
        self.assertIsNone(parsed.target)

    def test_left_of_without_to_the(self):
        parsed = parse_instruction("Find the red car left of the black car.")
        self.assertEqual(parsed.anchors[0].target_relative_to_anchor, "left")

    def test_object_prefix_format(self):
        text = (
            "Object:a black SUV<at the top left>[A blue bus is driving on the "
            "road, there is a black SUV driving at the top left.]"
        )
        parsed = parse_instruction(text)
        self.assertEqual(parsed.parser, "rule_prefix")
        self.assertEqual(parsed.parse_status, "ok")
        self.assertEqual(parsed.target.category, "suv")
        self.assertIn("black", parsed.target.attributes)
        self.assertEqual(len(parsed.anchors), 1)
        self.assertEqual(parsed.anchors[0].category, "bus")
        self.assertEqual(parsed.anchors[0].target_relative_to_anchor, "upper_left")
        self.assertEqual(parsed.anchors[0].relation_to_target, "lower_right")


if __name__ == "__main__":
    unittest.main()
