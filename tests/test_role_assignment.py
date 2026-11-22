"""Role-assignment tests: multi-label, spatial consistency, no GT."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.language.rule_parser import parse_instruction  # noqa: E402
from rpds.relation.role_assignment import Instance, assign_roles  # noqa: E402


class TestRoleAssignment(unittest.TestCase):
    def setUp(self):
        self.text = "Find the red car to the left of the black car."
        self.parsed = parse_instruction(self.text)

    def instances(self, red_right=False):
        left = [0, 0, 40, 40]
        right = [100, 0, 140, 40]
        red_box, black_box = (right, left) if red_right else (left, right)
        return [
            Instance(
                instance_id=1,
                category="car",
                bbox=red_box,
                detection_confidence=0.9,
                phrase_scores={"the red car": 0.9},
            ),
            Instance(
                instance_id=2,
                category="car",
                bbox=black_box,
                detection_confidence=0.9,
                phrase_scores={"the black car": 0.9},
            ),
            Instance(
                instance_id=3,
                category="car",
                bbox=[200, 200, 240, 240],
                detection_confidence=0.8,
                phrase_scores={"the blue car": 0.8},
            ),
        ]

    def test_red_left_black_right(self):
        roles = {r.instance_id: r for r in assign_roles(self.parsed, self.instances())}
        self.assertGreater(roles[1].target_score, 0.3)
        self.assertGreater(roles[2].anchor_score, 0.3)
        self.assertIn("target_candidate", roles[1].roles)
        self.assertIn("anchor_candidate", roles[2].roles)
        # The blue car is neither target nor anchor; with high detection
        # confidence it may be a distractor, but it is never the best target.
        self.assertLess(roles[3].target_score, roles[1].target_score)

    def test_spatial_inversion_lowers_target_score(self):
        # Only the two cars; the unrelated blue car would otherwise provide a
        # spurious anchor candidate under the recall-first policy.
        correct_instances = self.instances()[:2]
        inverted_instances = self.instances(red_right=True)[:2]
        correct = {
            r.instance_id: r for r in assign_roles(self.parsed, correct_instances)
        }
        inverted = {
            r.instance_id: r
            for r in assign_roles(self.parsed, inverted_instances)
        }
        self.assertLess(inverted[1].target_score, correct[1].target_score)
        self.assertLess(inverted[2].anchor_score, correct[2].anchor_score)

    def test_no_anchor_keeps_all_red_candidates(self):
        parsed = parse_instruction("Find the red car.")
        instances = [
            Instance(1, "car", [0, 0, 20, 20], 0.9, phrase_scores={"the red car": 0.9}),
            Instance(2, "car", [50, 50, 70, 70], 0.9, phrase_scores={"the red car": 0.8}),
            Instance(3, "car", [90, 90, 110, 110], 0.9, phrase_scores={"the black car": 0.9}),
        ]
        roles = {r.instance_id: r for r in assign_roles(parsed, instances)}
        self.assertIn("target_candidate", roles[1].roles)
        self.assertIn("target_candidate", roles[2].roles)
        # Attribute-conflicting cars may remain plausible candidates under the
        # recall-first policy, but they must rank below the matching targets.
        self.assertLess(roles[3].target_score, roles[1].target_score)

        # Incompatible categories are never target candidates.
        bus = Instance(
            4, "bus", [300, 300, 340, 340], 0.9, phrase_scores={"the black bus": 0.9}
        )
        roles_bus = {r.instance_id: r for r in assign_roles(parsed, instances + [bus])}
        self.assertNotIn("target_candidate", roles_bus[4].roles)

    def test_unparsed_is_all_uncertain(self):
        parsed = parse_instruction("Locate the object.")
        roles = assign_roles(parsed, self.instances())
        self.assertTrue(all(r.uncertainty == 1.0 for r in roles))
        self.assertTrue(all("unparsed" in r.roles for r in roles))

    def test_detector_label_token_subset_matches_target(self):
        parsed = parse_instruction("A white-topped red sedan was driving in the lane.")
        instance = Instance(
            1,
            "car",
            [0, 0, 50, 50],
            0.54,
            phrase_scores={"white - topped red sedan car": 0.54},
        )
        role = assign_roles(parsed, [instance])[0]
        self.assertGreater(role.target_score, 0.3)
        self.assertIn("target_candidate", role.roles)

    def test_near_relation_uses_distance(self):
        parsed = parse_instruction(
            "A white car was parked in the space with a black car near it."
        )
        instances = [
            Instance(1, "car", [0, 0, 50, 50], 0.9, phrase_scores={"a white car": 0.9}),
            Instance(2, "car", [20, 0, 70, 50], 0.9, phrase_scores={"a black car": 0.9}),
        ]
        roles = {
            r.instance_id: r
            for r in assign_roles(
                parsed, instances, image_width=1000, image_height=1000
            )
        }
        self.assertEqual(parsed.anchors[0].relation_to_target, "near")
        self.assertGreater(roles[1].target_score, 0.3)
        self.assertGreater(roles[2].anchor_score, 0.3)

    def test_context_category(self):
        parsed = parse_instruction(
            "A red car is parked on the road with a black car on the left."
        )
        instances = [
            Instance(1, "car", [100, 0, 140, 40], 0.9, phrase_scores={"a red car": 0.9}),
            Instance(2, "car", [0, 0, 40, 40], 0.9, phrase_scores={"a black car": 0.9}),
            Instance(3, "road", [0, 100, 400, 200], 0.9),
        ]
        roles = {r.instance_id: r for r in assign_roles(parsed, instances)}
        self.assertGreater(roles[3].context_score, 0.5)
        self.assertIn("context", roles[3].roles)


if __name__ == "__main__":
    unittest.main()
