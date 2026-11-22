"""v2 GT-isolation contract: inference modules never import evaluation GT code."""
import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rpds.grounding.aerialvg_adapter import AerialVGAdapter  # noqa: E402
from rpds.language.rule_parser import parse_instruction  # noqa: E402
from rpds.relation.role_assignment import assign_roles  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INFERENCE_FILES = [
    "src/rpds/language/rule_parser.py",
    "src/rpds/language/qwen_parser.py",
    "src/rpds/perception/grounding_dino.py",
    "src/rpds/perception/sam2.py",
    "src/rpds/relation/role_assignment.py",
    "src/rpds/grounding/aerialvg_adapter.py",
]


class TestInferenceSignaturesV2(unittest.TestCase):
    def test_parser_takes_text_only(self):
        params = list(inspect.signature(parse_instruction).parameters)
        self.assertEqual(params, ["text"])

    def test_role_assignment_has_no_gt_argument(self):
        params = set(inspect.signature(assign_roles).parameters)
        self.assertEqual(
            params,
            {"parsed", "instances", "config", "image_width", "image_height"},
        )

    def test_predict_signature_unchanged(self):
        params = set(inspect.signature(AerialVGAdapter.predict).parameters)
        self.assertEqual(
            params,
            {"self", "image", "instruction", "sample_id", "topk", "measure_memory"},
        )


class TestInferenceDoesNotImportGTEvaluation(unittest.TestCase):
    def test_inference_modules_do_not_import_anchor_matching(self):
        for relative in INFERENCE_FILES:
            text = (PROJECT_ROOT / relative).read_text()
            self.assertNotIn(
                "anchor_matching",
                text,
                f"inference module imports GT evaluation code: {relative}",
            )


if __name__ == "__main__":
    unittest.main()
