"""v2 role-assignment tests: nearest ranking, uncertainty, margin."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.language.rule_parser import parse_instruction  # noqa: E402
from rpds.relation.role_assignment import (  # noqa: E402
    Instance,
    RoleConfig,
    assign_roles,
)


def _near_instances(scale: int):
    return [
        Instance(1, "car", [0, 0, 40, 40], 0.9, phrase_scores={"the red car": 0.9}),
        Instance(
            2,
            "car",
            [10 * scale, 0, 10 * scale + 40, 40],
            0.9,
            phrase_scores={"the black car": 0.9},
        ),
        Instance(
            3,
            "car",
            [100 * scale, 0, 100 * scale + 40, 40],
            0.9,
            phrase_scores={"the black car": 0.9},
        ),
        Instance(
            4,
            "car",
            [200 * scale, 0, 200 * scale + 40, 40],
            0.9,
            phrase_scores={"the black car": 0.9},
        ),
    ]


class TestNearestRanking(unittest.TestCase):
    def test_nearest_ranks_by_distance_and_is_scale_invariant(self):
        parsed = parse_instruction("A red car is nearest to a black car.")
        scores = []
        for scale in (1, 100):
            roles = {
                role.instance_id: role
                for role in assign_roles(
                    parsed,
                    _near_instances(scale),
                    image_width=1000 * scale,
                    image_height=1000 * scale,
                )
            }
            scores.append(
                [roles[index].anchor_score for index in (2, 3, 4)]
            )
        self.assertAlmostEqual(scores[0][0], 0.9, places=5)
        self.assertAlmostEqual(scores[0][1], 0.765, places=5)
        self.assertAlmostEqual(scores[0][2], 0.63, places=5)
        for left, right in zip(scores[0], scores[1]):
            self.assertAlmostEqual(left, right, places=5)

    def test_near_uses_relative_not_fixed_threshold(self):
        parsed = parse_instruction("A red car is near a black car.")
        scores = []
        for scale in (1, 100):
            roles = {
                role.instance_id: role
                for role in assign_roles(
                    parsed,
                    _near_instances(scale),
                    image_width=1000 * scale,
                    image_height=1000 * scale,
                )
            }
            scores.append([roles[index].anchor_score for index in (2, 3, 4)])
        for left, right in zip(scores[0], scores[1]):
            self.assertAlmostEqual(left, right, places=5)
        self.assertGreater(scores[0][0], scores[0][1])


class TestUncertainRelations(unittest.TestCase):
    def test_front_relation_disables_strong_distractor(self):
        parsed = parse_instruction(
            "A red car is parked in front of a black car."
        )
        instances = [
            Instance(1, "car", [0, 0, 40, 40], 0.9, phrase_scores={"the red car": 0.9}),
            Instance(2, "car", [100, 0, 140, 40], 0.9, phrase_scores={"the black car": 0.9}),
            Instance(3, "bus", [200, 200, 240, 240], 0.9, phrase_scores={"the white bus": 0.9}),
        ]
        roles = assign_roles(
            parsed, instances, image_width=1000, image_height=1000
        )
        for role in roles:
            self.assertTrue(role.relation_uncertain)
            self.assertNotIn("distractor", role.roles)
            self.assertEqual(role.distractor_score, 0.0)
            self.assertGreaterEqual(role.uncertainty, 0.6)

    def test_uncertain_margin_marks_borderline_as_uncertain(self):
        parsed = parse_instruction("Find the red car.")
        instance = Instance(
            1,
            "car",
            [0, 0, 40, 40],
            1.0,
            phrase_scores={"the red car": 0.1},
        )
        config = RoleConfig(target_min_score=0.20, uncertain_margin=0.15)
        role = assign_roles(parsed, [instance], config=config)[0]
        self.assertIn("uncertain", role.roles)
        self.assertNotIn("distractor", role.roles)
        self.assertGreaterEqual(role.uncertainty, 0.5)

    def test_zero_margin_does_not_create_borderline_uncertainty(self):
        parsed = parse_instruction("Find the red car.")
        instance = Instance(
            1,
            "car",
            [0, 0, 40, 40],
            1.0,
            phrase_scores={"the red car": 0.1},
        )
        config = RoleConfig(target_min_score=0.20, uncertain_margin=0.0)
        role = assign_roles(parsed, [instance], config=config)[0]
        self.assertNotIn("uncertain", role.roles)


if __name__ == "__main__":
    unittest.main()
