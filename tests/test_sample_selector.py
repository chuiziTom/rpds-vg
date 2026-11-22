"""Tests for deterministic, image-disjoint sample selection."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.data.sample_selector import SampleRecord, select_samples  # noqa: E402


def make_record(split: str, index: int, num_regions: int, area: float = 0.01) -> SampleRecord:
    width, height = 1000, 1000
    side = int((area * width * height) ** 0.5)
    regions = [{"bbox": [10, 10, 10 + side, 10 + side], "phrase": "a red car"}]
    for k in range(1, num_regions):
        regions.append(
            {
                "bbox": [100 + 20 * k, 100 + 20 * k, 150 + 20 * k, 150 + 20 * k],
                "phrase": "a black car",
                "realation": "on the left",
            }
        )
    return SampleRecord(
        split=split,
        index=index,
        filename=f"{split}_{index:04d}.jpg",
        width=width,
        height=height,
        caption="A red car to the left of a black car.",
        regions=regions,
    )


class TestSampleSelection(unittest.TestCase):
    def setUp(self):
        self.eval_pool = []
        for i in range(120):
            num_regions = 1 if i % 12 == 0 else (3 if i % 5 == 0 else 2)
            area = 0.0001 if i % 7 == 0 else 0.01
            self.eval_pool.append(make_record("test", i, num_regions, area))
        self.debug_pool = []
        for i in range(80):
            num_regions = 1 if i % 10 == 0 else (3 if i % 4 == 0 else 2)
            self.debug_pool.append(make_record("val", i, num_regions))

    def test_counts_and_disjoint_images(self):
        eval_set, debug_set = select_samples(
            self.eval_pool, self.debug_pool, eval_count=60, debug_count=20, seed=42
        )
        self.assertEqual(len(eval_set), 60)
        self.assertEqual(len(debug_set), 20)
        eval_images = {r.filename for r in eval_set}
        debug_images = {r.filename for r in debug_set}
        self.assertFalse(eval_images & debug_images)
        self.assertEqual(len(eval_images), 60)
        self.assertEqual(len(debug_images), 20)

    def test_deterministic_with_seed(self):
        first = select_samples(
            self.eval_pool, self.debug_pool, eval_count=40, debug_count=10, seed=7
        )
        second = select_samples(
            self.eval_pool, self.debug_pool, eval_count=40, debug_count=10, seed=7
        )
        self.assertEqual(
            [r.filename for r in first[0]], [r.filename for r in second[0]]
        )
        self.assertEqual(
            [r.filename for r in first[1]], [r.filename for r in second[1]]
        )

    def test_strata_are_populated(self):
        eval_set, _ = select_samples(
            self.eval_pool, self.debug_pool, eval_count=80, debug_count=10, seed=3
        )
        strata = {r.stratum(0.0005) for r in eval_set}
        self.assertIn("attribute_only", strata)
        self.assertIn("relation", strata)
        self.assertIn("multi_anchor", strata)
        self.assertIn("small_target", strata)


if __name__ == "__main__":
    unittest.main()
