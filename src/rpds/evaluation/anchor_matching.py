"""Evaluation-only matching of parsed anchors to auxiliary GT regions.

AerialVG annotations may contain more than one auxiliary region. The v1 metric
used only ``regions[1]``, which under-counts multi-anchor cases and can match
the wrong object. This module matches every auxiliary GT region with a clear
semantic correspondence to a parsed anchor phrase, one-to-one, before computing
anchor candidate recall.

GT is only used here, after predictions/roles exist.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from rpds.evaluation.metrics import box_iou
from rpds.language.rule_parser import ATTRIBUTE_WORDS, CATEGORY_SYNONYMS
from rpds.language.schema import ParsedInstruction

DETERMINER_RE = re.compile(r"^(a|an|the|this|that|these|those)\s+", re.I)
TOKEN_RE = re.compile(r"[a-z0-9]+")

CATEGORY_GROUPS = {
    frozenset(("car", "suv")),
    frozenset(("car", "van")),
    frozenset(("suv", "van")),
    frozenset(("van", "truck")),
    frozenset(("truck", "bus")),
    frozenset(("van", "bus")),
}


def normalize_phrase(text: str) -> str:
    text = DETERMINER_RE.sub("", (text or "").strip().lower())
    return re.sub(r"\s+", " ", text).strip()


def phrase_tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall((text or "").lower()))


def phrase_category(text: str) -> str | None:
    for token in TOKEN_RE.findall((text or "").lower()):
        if token in CATEGORY_SYNONYMS:
            return CATEGORY_SYNONYMS[token]
    return None


def _category_compatible(left: str | None, right: str | None) -> bool:
    if left is None or right is None:
        return True
    if left == right:
        return True
    return frozenset((left, right)) in CATEGORY_GROUPS


def phrase_similarity(gt_phrase: str, anchor_phrase: str) -> float:
    """Semantic similarity in [0, 1] for evaluating anchor correspondence."""
    gt_tokens = phrase_tokens(gt_phrase)
    anchor_tokens = phrase_tokens(anchor_phrase)
    if not gt_tokens or not anchor_tokens:
        return 0.0

    gt_category = phrase_category(gt_phrase)
    anchor_category = phrase_category(anchor_phrase)
    if not _category_compatible(gt_category, anchor_category):
        return 0.0

    token_jaccard = len(gt_tokens & anchor_tokens) / len(gt_tokens | anchor_tokens)
    gt_attrs = gt_tokens & ATTRIBUTE_WORDS
    anchor_attrs = anchor_tokens & ATTRIBUTE_WORDS
    if gt_attrs and anchor_attrs:
        attr_score = len(gt_attrs & anchor_attrs) / len(gt_attrs | anchor_attrs)
    elif gt_attrs or anchor_attrs:
        # One side omits the attribute: uncertain, not a contradiction.
        attr_score = 0.5
    else:
        attr_score = 1.0
    category_score = 1.0 if gt_category == anchor_category else 0.7
    return 0.55 * token_jaccard + 0.30 * attr_score + 0.15 * category_score


@dataclass
class AnchorMatch:
    gt_index: int
    anchor_index: int
    similarity: float
    gt_phrase: str
    anchor_phrase: str
    gt_bbox: list[float] | None = None

    def to_dict(self) -> dict:
        return {
            "gt_index": self.gt_index,
            "anchor_index": self.anchor_index,
            "similarity": round(self.similarity, 4),
            "gt_phrase": self.gt_phrase,
            "anchor_phrase": self.anchor_phrase,
        }


@dataclass
class AnchorMatchResult:
    matches: list[AnchorMatch] = field(default_factory=list)
    unmatched_gt_indices: list[int] = field(default_factory=list)
    unmatched_anchor_indices: list[int] = field(default_factory=list)


def match_anchors(
    parsed: ParsedInstruction,
    gt_regions: list[dict],
    similarity_threshold: float = 0.5,
) -> AnchorMatchResult:
    """Greedy one-to-one matching of auxiliary GT regions to parsed anchors."""
    auxiliary = [
        (index, region)
        for index, region in enumerate(gt_regions)
        if index > 0 and str(region.get("phrase", "")).strip()
    ]
    candidates: list[tuple[float, int, int]] = []
    for gt_index, region in auxiliary:
        gt_phrase = str(region.get("phrase", ""))
        for anchor_index, anchor in enumerate(parsed.anchors):
            similarity = phrase_similarity(gt_phrase, anchor.phrase)
            if similarity >= similarity_threshold:
                candidates.append((similarity, gt_index, anchor_index))
    candidates.sort(reverse=True)

    matches: list[AnchorMatch] = []
    used_gt: set[int] = set()
    used_anchors: set[int] = set()
    for similarity, gt_index, anchor_index in candidates:
        if gt_index in used_gt or anchor_index in used_anchors:
            continue
        region = gt_regions[gt_index]
        matches.append(
            AnchorMatch(
                gt_index=gt_index,
                anchor_index=anchor_index,
                similarity=similarity,
                gt_phrase=str(region.get("phrase", "")),
                anchor_phrase=parsed.anchors[anchor_index].phrase,
                gt_bbox=region.get("bbox"),
            )
        )
        used_gt.add(gt_index)
        used_anchors.add(anchor_index)

    return AnchorMatchResult(
        matches=matches,
        unmatched_gt_indices=[idx for idx, _ in auxiliary if idx not in used_gt],
        unmatched_anchor_indices=[
            idx for idx in range(len(parsed.anchors)) if idx not in used_anchors
        ],
    )


def candidate_recall(
    instance_bboxes: dict[int, list[float]],
    candidate_ids: list[int],
    gt_bbox: list[float],
    iou_threshold: float = 0.5,
) -> tuple[float, list[float]]:
    """Max IoU between candidate boxes and one GT box, plus the hit flag."""
    boxes = [
        instance_bboxes[instance_id]
        for instance_id in candidate_ids
        if instance_id in instance_bboxes
    ]
    if not boxes:
        return 0.0, []
    ious = box_iou(
        np.asarray(boxes, dtype=np.float32),
        np.asarray([gt_bbox], dtype=np.float32),
    )[:, 0]
    return float(ious.max()), ious.tolist()


def anchor_candidate_recall(
    instance_bboxes: dict[int, list[float]],
    anchor_ids: list[int],
    matches: list[AnchorMatch],
    iou_threshold: float = 0.5,
) -> dict:
    """Anchor recall over semantically matched GT anchors (not just regions[1])."""
    details = []
    hits = 0
    for match in matches:
        gt_bbox = match.gt_bbox
        if gt_bbox is None:
            continue
        best_iou, ious = candidate_recall(
            instance_bboxes, anchor_ids, gt_bbox, iou_threshold
        )
        hit = best_iou > iou_threshold
        hits += int(hit)
        details.append(
            {
                "gt_index": match.gt_index,
                "anchor_index": match.anchor_index,
                "gt_phrase": match.gt_phrase,
                "anchor_phrase": match.anchor_phrase,
                "similarity": round(match.similarity, 4),
                "best_iou": round(best_iou, 4),
                "hit": hit,
            }
        )
    return {
        "num_matched_anchors": len(details),
        "hits": hits,
        "recall": float(hits / len(details)) if details else 0.0,
        "details": details,
    }
