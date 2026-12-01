"""GT isolation guarantees (task-book requirement 14).

The inference path must be provably GT-free:

* no inference module imports the GT-side helpers,
* the manifests themselves carry no GT fields,
* ``assert_no_gt`` rejects any record that does.
"""
import re
from pathlib import Path

import pytest

from rpds.common import PROJECT_ROOT, read_jsonl
from rpds.evaluation.selection import assert_no_gt

INFERENCE_FILES = [
    "src/rpds/model_runner.py",
    "src/rpds/attention/capture.py",
    "src/rpds/attention/reallocation.py",
    "src/rpds/attention/spatial_prior.py",
    "src/rpds/language/rule_parser.py",
    "src/rpds/attention/token_roles.py",
    "scripts/r01/run_attention_reallocation.py",
]

GT_PATTERNS = [
    r"anchor_matching",
    r"gt_roles",
    r"annotation_val",
    r"annotation_test",
    r"vg_(val|test|train)_odvg",
    r"\.jsonl'\]\s*for",
]


@pytest.mark.parametrize("rel", INFERENCE_FILES)
def test_inference_file_has_no_gt_dependency(rel):
    src = (PROJECT_ROOT / rel).read_text()
    for pat in GT_PATTERNS:
        assert not re.search(pat, src), f"{rel} references GT helper / file: {pat}"


def test_assert_no_gt_rejects_boxes():
    for bad in ({"filename": "a.jpg", "boxes": []},
                {"filename": "a.jpg", "regions": []},
                {"filename": "a.jpg", "gt_box": [0, 0, 1, 1]}):
        with pytest.raises(AssertionError):
            assert_no_gt(bad)


def test_assert_no_gt_accepts_manifest_rows():
    ok = {"sample_key": "val:x.jpg", "split": "val", "filename": "x.jpg",
          "caption": "A red car.", "stratum": "attribute_only",
          "parse_status": "ok", "parsed_relation": "left",
          "n_parsed_anchors": 1, "image_width": 100, "image_height": 100}
    assert_no_gt(ok)


@pytest.mark.parametrize("split", ["val", "test"])
def test_manifests_carry_no_ground_truth(split):
    path = PROJECT_ROOT / "results" / "r01_attention" / "manifests" / f"{split}.jsonl"
    if not path.exists():
        pytest.skip("manifest not generated yet")
    rows = read_jsonl(path)
    assert rows
    allowed = {"sample_key", "split", "filename", "caption", "stratum", "parse_status",
               "parsed_relation", "n_parsed_anchors", "image_width", "image_height"}
    for r in rows:
        assert set(r) <= allowed, set(r) - allowed
        assert_no_gt(r)


def test_manifest_images_are_unique():
    for split in ("val", "test"):
        path = PROJECT_ROOT / "results" / "r01_attention" / "manifests" / f"{split}.jsonl"
        if not path.exists():
            continue
        rows = read_jsonl(path)
        names = [r["filename"] for r in rows]
        assert len(names) == len(set(names)), "one instruction per image violated"


def test_val_and_test_manifests_are_image_disjoint():
    pv = PROJECT_ROOT / "results" / "r01_attention" / "manifests" / "val.jsonl"
    pt = PROJECT_ROOT / "results" / "r01_attention" / "manifests" / "test.jsonl"
    if not (pv.exists() and pt.exists()):
        pytest.skip("manifests not generated yet")
    v = {r["filename"] for r in read_jsonl(pv)}
    t = {r["filename"] for r in read_jsonl(pt)}
    assert not (v & t)
