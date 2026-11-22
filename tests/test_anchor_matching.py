"""Anchor matching/recall tests for all auxiliary GT regions."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.evaluation.anchor_matching import (  # noqa: E402
    anchor_candidate_recall,
    match_anchors,
    phrase_similarity,
)
from rpds.language.rule_parser import parse_instruction  # noqa: E402


class TestPhraseSimilarity(unittest.TestCase):
    def test_white_sedan_matches_white_suv(self):
        self.assertGreater(
            phrase_similarity("a white sedan", "a white SUV"), 0.5
        )

    def test_silver_suv_does_not_match_white_suv(self):
        self.assertLess(
            phrase_similarity("a silver SUV", "a white SUV"), 0.5
        )

    def test_attribute_omission_is_tolerated(self):
        self.assertGreater(
            phrase_similarity("a white sedan", "a sedan"), 0.5
        )


class TestAnchorMatching(unittest.TestCase):
    def setUp(self):
        self.parsed = parse_instruction(
            "Find the red car left of the black car and below the white bus."
        )
        self.gt_regions = [
            {"phrase": "a red car", "bbox": [0, 0, 50, 50]},
            {"phrase": "a black car", "bbox": [100, 0, 150, 50]},
            {"phrase": "a white bus", "bbox": [0, 100, 50, 150]},
            {"phrase": "a residential building", "bbox": [200, 200, 400, 400]},
        ]

    def test_matches_all_semantically_corresponding_auxiliary_regions(self):
        result = match_anchors(self.parsed, self.gt_regions)
        self.assertEqual(len(result.matches), 2)
        self.assertEqual(
            {match.gt_index for match in result.matches}, {1, 2}
        )
        self.assertEqual(result.unmatched_gt_indices, [3])
        self.assertEqual(result.unmatched_anchor_indices, [])

    def test_one_to_one_matching(self):
        parsed = parse_instruction(
            "Find the red car with a white SUV above it."
        )
        gt_regions = [
            {"phrase": "a red car", "bbox": [0, 0, 10, 10]},
            {"phrase": "a white SUV", "bbox": [20, 20, 30, 30]},
            {"phrase": "a white SUV", "bbox": [40, 40, 50, 50]},
        ]
        result = match_anchors(parsed, gt_regions)
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(len(result.unmatched_gt_indices), 1)

    def test_anchor_recall_over_matched_anchors(self):
        result = match_anchors(self.parsed, self.gt_regions)
        instance_bboxes = {
            1: [99, -1, 151, 51],
            2: [-1, 99, 51, 151],
        }
        recall = anchor_candidate_recall(
            instance_bboxes, [1, 2], result.matches
        )
        self.assertEqual(recall["num_matched_anchors"], 2)
        self.assertEqual(recall["hits"], 2)
        self.assertAlmostEqual(recall["recall"], 1.0, places=5)

        partial = anchor_candidate_recall(
            instance_bboxes, [1], result.matches
        )
        self.assertEqual(partial["hits"], 1)
        self.assertAlmostEqual(partial["recall"], 0.5, places=5)

    def test_no_matched_anchor_is_zero_recall(self):
        parsed = parse_instruction("Find the red car.")
        result = match_anchors(parsed, [{"phrase": "a red car", "bbox": [0, 0, 1, 1]}])
        self.assertEqual(result.matches, [])
        recall = anchor_candidate_recall({}, [], result.matches)
        self.assertEqual(recall["recall"], 0.0)


if __name__ == "__main__":
    unittest.main()
