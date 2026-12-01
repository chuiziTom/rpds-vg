"""GT-side role description for the attention diagnostic (evaluation only).

*** GT ISOLATION ***
Only imported by ``run_attention_diagnostic.py`` and
``make_attention_maps.py`` — i.e. by analysis/visualisation processes, never by
the inference runner.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from ..language.schema import ParsedInstruction, inverse_relation
from ..evaluation.anchor_matching import match_anchors

_DIR_RE = re.compile(
    r"(top[\s\-]?left|top[\s\-]?right|bottom[\s\-]?left|bottom[\s\-]?right|"
    r"upper[\s\-]?left|upper[\s\-]?right|lower[\s\-]?left|lower[\s\-]?right|"
    r"left|right|above|below|over|under|front|behind|near)",
    re.I,
)

_ALIASES = {
    "left": "left", "right": "right", "above": "above", "below": "below",
    "over": "above", "under": "below", "top": "above", "bottom": "below",
    "top left": "upper_left", "top-right": "upper_right",
    "bottom left": "lower_left", "bottom-right": "lower_right",
    "front": "front", "behind": "behind", "near": "near",
}


def normalize_gt_relation(raw: Optional[str]) -> str:
    """Canonicalise a raw ``realation`` string to the parser's vocabulary."""
    if raw is None:
        return "none"
    s = str(raw).strip().lower()
    m = _DIR_RE.search(s)
    if not m:
        return "none"
    tok = re.sub(r"[\s\-]+", " ", m.group(1).lower())
    if tok in _ALIASES:
        return _ALIASES[tok]
    tok = tok.replace(" ", "_")
    return _ALIASES.get(tok, tok)


def to_target_frame(anchor_relation: str) -> str:
    """Where the TARGET is relative to the ANCHOR (flip the anchor-frame one)."""
    if anchor_relation in ("none", None):
        return "none"
    return inverse_relation(anchor_relation) or anchor_relation


def xyxy_to_norm(box: List[float], w: float, h: float) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return [x1 / w, y1 / h, x2 / w, y2 / h]


def xyxy_to_cxcywh(box: List[float]) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]


def gt_roles(record: dict, parsed: ParsedInstruction,
             match_threshold: float = 0.5) -> Dict:
    """Target box, matched anchor box, and the relation in target frame."""
    regions = record["grounding"]["regions"]
    w, h = float(record["width"]), float(record["height"])
    t_xyxy = xyxy_to_norm(regions[0]["bbox"], w, h)
    out = {
        "n_regions": len(regions),
        "target_box_xyxy": t_xyxy,
        "target_box_cxcywh": xyxy_to_cxcywh(t_xyxy),
        "anchor_box_xyxy": None,
        "anchor_phrase_gt": None,
        "anchor_relation_gt": "none",
        "relation_target_frame": "none",
        "anchor_match_similarity": 0.0,
        "all_boxes_xyxy": [xyxy_to_norm(g["bbox"], w, h) for g in regions],
    }

    idx = None
    if parsed is not None and parsed.anchors:
        res = match_anchors(parsed, regions, similarity_threshold=match_threshold)
        if res.matches:
            best = max(res.matches, key=lambda m: m.similarity)
            idx = best.gt_index
            out["anchor_match_similarity"] = best.similarity
    if idx is None and len(regions) > 1:
        idx = 1  # diagnostic fallback only
        out["anchor_match_similarity"] = 0.0

    if idx is not None and idx < len(regions):
        g = regions[idx]
        out["anchor_box_xyxy"] = xyxy_to_norm(g["bbox"], w, h)
        out["anchor_phrase_gt"] = g.get("phrase")
        rel = normalize_gt_relation(g.get("realation"))
        out["anchor_relation_gt"] = rel
        out["relation_target_frame"] = to_target_frame(rel)
    return out
