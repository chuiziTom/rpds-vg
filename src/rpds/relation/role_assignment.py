"""Multi-label instance role assignment for RPDS.

Design constraints from the experiment protocol:
  * never use ground truth;
  * keep *all* plausible target candidates, not only the best one;
  * an instance that is merely "not the best target" is not automatically a
    distractor;
  * target/anchor protection outranks distractor suppression downstream.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rpds.language.rule_parser import ATTRIBUTE_WORDS
from rpds.language.schema import Entity, ParsedInstruction
from rpds.relation.geometry import (
    normalized_distance,
    relation_score,
    relative_relations,
)

DETERMINER_RE = re.compile(r"^(a|an|the|this|that|these|those)\s+", re.I)

STATIC_CONTEXT_CATEGORIES = {
    "road",
    "ground",
    "parking lot",
    "lane",
    "sidewalk",
    "intersection",
    "field",
    "grass",
    "building",
    "tree",
}

CATEGORY_COMPATIBILITY = {
    frozenset(("car", "car")): 1.0,
    frozenset(("suv", "suv")): 1.0,
    frozenset(("van", "van")): 1.0,
    frozenset(("truck", "truck")): 1.0,
    frozenset(("bus", "bus")): 1.0,
    frozenset(("car", "suv")): 0.8,
    frozenset(("car", "van")): 0.7,
    frozenset(("suv", "van")): 0.7,
    frozenset(("van", "truck")): 0.7,
    frozenset(("car", "truck")): 0.5,
    frozenset(("suv", "truck")): 0.5,
    frozenset(("truck", "bus")): 0.5,
    frozenset(("van", "bus")): 0.5,
}


def _normalize_phrase(text: str) -> str:
    text = DETERMINER_RE.sub("", (text or "").strip().lower())
    return re.sub(r"\s+", " ", text)


def _tokens(text: str) -> set[str]:
    """Content tokens; hyphens/punctuation are split so 'white-topped' matches
    the detector label 'white - topped'."""
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def category_compatibility(left: str, right: str) -> float:
    if left == right:
        return 1.0
    return CATEGORY_COMPATIBILITY.get(frozenset((left, right)), 0.0)


@dataclass
class Instance:
    instance_id: int
    category: str
    bbox: list[float]  # xyxy pixels
    detection_confidence: float = 1.0
    phrase: str = ""
    phrase_scores: dict[str, float] = field(default_factory=dict)

    def semantic_score(self, entity: Entity, strict: bool = False) -> float:
        """Phrase score if available, otherwise category compatibility.

        When ``phrase_scores`` is non-empty it is authoritative: a missing
        attribute-specific phrase (e.g. "red car" for a black car) must not fall
        back to a high category-only score.

        ``strict=True`` is used only for nearest-neighbour distance ranking: an
        explicit attribute conflict then removes the instance from the ranking
        pool. Role labels still use the default recall-first soft penalty.
        """
        if self.phrase_scores:
            target_phrase = _normalize_phrase(entity.phrase)
            target_category = _normalize_phrase(entity.category)
            target_tokens = _tokens(entity.phrase)
            target_attrs = {attr.lower() for attr in entity.attributes}
            best = 0.0
            for phrase, score in self.phrase_scores.items():
                normalized = _normalize_phrase(phrase)
                tokens = _tokens(phrase)
                if normalized in {target_phrase, target_category}:
                    best = max(best, float(score))
                elif target_tokens and target_tokens.issubset(tokens):
                    # Detector labels often add words ("... car") or split
                    # hyphens; a token-subset match is still the same phrase.
                    best = max(best, float(score))
                elif target_category and target_category in tokens:
                    # Attribute labels from Grounding DINO are noisy. A
                    # conflict lowers confidence but must not delete a
                    # plausible candidate (the spec forbids equating "not the
                    # best target" with "remove").
                    phrase_attrs = tokens & ATTRIBUTE_WORDS
                    conflict = bool(
                        target_attrs
                        and phrase_attrs
                        and not (phrase_attrs & target_attrs)
                    )
                    if conflict and strict:
                        continue
                    factor = 0.85 if conflict else (0.9 if target_attrs else 1.0)
                    best = max(best, float(score) * factor)
                else:
                    # Generic detector labels ("car" for an SUV target) are
                    # still plausible; use the category compatibility prior.
                    compatibility = category_compatibility(
                        self.category, entity.category
                    )
                    if compatibility <= 0:
                        continue
                    phrase_attrs = tokens & ATTRIBUTE_WORDS
                    conflict = bool(
                        target_attrs
                        and phrase_attrs
                        and not (phrase_attrs & target_attrs)
                    )
                    if conflict and strict:
                        continue
                    factor = 0.85 if conflict else (0.9 if target_attrs else 1.0)
                    best = max(best, float(score) * compatibility * factor)
            return best
        compatibility = category_compatibility(self.category, entity.category)
        if compatibility <= 0:
            return 0.0
        # Attributes cannot be verified from the category alone.
        return compatibility * (0.8 if entity.attributes else 1.0)


@dataclass
class RoleConfig:
    # Conservative defaults: low thresholds keep plausible candidates rather
    # than silently deleting a possible target. Tuned on the 20-sample debug
    # split, never on test GT.
    target_min_score: float = 0.20
    anchor_min_score: float = 0.15
    context_min_score: float = 0.50
    distractor_min_score: float = 0.50
    uncertain_margin: float = 0.15


@dataclass
class InstanceRole:
    instance_id: int
    target_score: float
    anchor_score: float
    context_score: float
    distractor_score: float
    uncertainty: float
    roles: list[str]
    best_anchor_id: int | None = None
    best_target_id: int | None = None
    relation_uncertain: bool = False

    def to_dict(self) -> dict:
        return {
            "instance_id": self.instance_id,
            "target_score": round(self.target_score, 4),
            "anchor_score": round(self.anchor_score, 4),
            "context_score": round(self.context_score, 4),
            "distractor_score": round(self.distractor_score, 4),
            "uncertainty": round(self.uncertainty, 4),
            "roles": self.roles,
            "best_anchor_id": self.best_anchor_id,
            "best_target_id": self.best_target_id,
            "relation_uncertain": self.relation_uncertain,
        }


def _distance_rank_scores(distances: list[float], expected: str) -> list[float]:
    """Relative distance scores for near/nearest.

    ``nearest`` ranks the closest distinct candidates (1.0 / 0.75 / 0.5); it
    never uses a fixed image-space threshold. ``near`` uses distances relative
    to the closest candidate (<=1.5x -> 1.0, <=2.5x -> 0.75). Both are
    scale-invariant, so changing all distances by a constant factor does not
    change the ranking.
    """
    if not distances:
        return []
    if expected == "nearest":
        unique = sorted(set(distances))
        rank_score = {
            distance: (1.0 if rank == 0 else 0.75 if rank == 1 else 0.5 if rank == 2 else 0.0)
            for rank, distance in enumerate(unique[:3])
        }
        return [rank_score.get(distance, 0.0) for distance in distances]
    min_distance = max(min(distances), 1e-9)
    return [
        1.0
        if distance <= 1.5 * min_distance
        else (0.75 if distance <= 2.5 * min_distance else 0.0)
        for distance in distances
    ]


def assign_roles(
    parsed: ParsedInstruction,
    instances: list[Instance],
    config: RoleConfig | None = None,
    image_width: float | None = None,
    image_height: float | None = None,
) -> list[InstanceRole]:
    config = config or RoleConfig()
    if instances:
        image_width = image_width or max(
            max(instance.bbox[2] for instance in instances), 1.0
        )
        image_height = image_height or max(
            max(instance.bbox[3] for instance in instances), 1.0
        )
    else:
        image_width = image_width or 1.0
        image_height = image_height or 1.0
    if parsed.target is None or parsed.parse_status == "unparsed":
        # Never guess on an unparsed instruction; downstream policies must
        # fall back to the original image.
        return [
            InstanceRole(
                instance_id=inst.instance_id,
                target_score=0.0,
                anchor_score=0.0,
                context_score=0.0,
                distractor_score=0.0,
                uncertainty=1.0,
                roles=["unparsed"],
            )
            for inst in instances
        ]

    supported_anchors = [
        anchor for anchor in parsed.anchors if anchor.relation_geometry_supported
    ]
    relation_uncertain = any(
        not anchor.relation_geometry_supported for anchor in parsed.anchors
    )
    has_relations = any(
        anchor.target_relative_to_anchor for anchor in supported_anchors
    )
    target_candidates = [
        inst
        for inst in instances
        if inst.semantic_score(parsed.target) > 0
    ]
    strict_target_candidates = [
        inst
        for inst in instances
        if inst.semantic_score(parsed.target, strict=True) > 0
    ]
    anchor_semantic = {}
    for anchor_idx, anchor in enumerate(parsed.anchors):
        for inst in instances:
            score = inst.semantic_score(anchor)
            if score > 0:
                anchor_semantic.setdefault(inst.instance_id, []).append(
                    (anchor_idx, score)
                )

    roles: list[InstanceRole] = []
    for inst in instances:
        semantic_target = inst.semantic_score(parsed.target)
        semantic_anchor = (
            max(score for _, score in anchor_semantic.get(inst.instance_id, []))
            if inst.instance_id in anchor_semantic
            else 0.0
        )

        # Spatial consistency: target relative to each anchor candidate.
        best_anchor_id = None
        best_target_spatial = 0.0
        if has_relations:
            for anchor_idx, anchor in enumerate(parsed.anchors):
                if not anchor.relation_geometry_supported:
                    continue
                expected = anchor.target_relative_to_anchor
                if not expected:
                    continue
                if expected in {"near", "nearest"}:
                    candidates = []
                    for other in instances:
                        if other.instance_id == inst.instance_id:
                            continue
                        if other.semantic_score(anchor, strict=True) <= 0:
                            continue
                        candidates.append(
                            (
                                other,
                                normalized_distance(
                                    inst.bbox,
                                    other.bbox,
                                    image_width,
                                    image_height,
                                ),
                            )
                        )
                    scores = _distance_rank_scores(
                        [distance for _, distance in candidates], expected
                    )
                    for (other, _), score in zip(candidates, scores):
                        if score > best_target_spatial:
                            best_target_spatial = score
                            best_anchor_id = other.instance_id
                else:
                    for other in instances:
                        if other.instance_id == inst.instance_id:
                            continue
                        if other.semantic_score(anchor) <= 0:
                            continue
                        actual = relative_relations(inst.bbox, other.bbox)
                        score = relation_score(actual, expected)
                        if score > best_target_spatial:
                            best_target_spatial = score
                            best_anchor_id = other.instance_id
            target_spatial_factor = 0.4 + 0.6 * best_target_spatial
        else:
            target_spatial_factor = 0.8  # no relation available; stay cautious

        # Spatial consistency: this instance as an anchor relative to targets.
        best_target_id = None
        best_anchor_spatial = 0.0
        if has_relations:
            for anchor_idx, _ in anchor_semantic.get(inst.instance_id, []):
                anchor = parsed.anchors[anchor_idx]
                if not anchor.relation_geometry_supported:
                    continue
                expected = anchor.relation_to_target
                if not expected:
                    continue
                if expected in {"near", "nearest"}:
                    # Rank all anchor-compatible instances around each target,
                    # then take this instance's rank score. Ranking only the
                    # single target candidate would give every anchor 1.0.
                    for target in strict_target_candidates:
                        if target.instance_id == inst.instance_id:
                            continue
                        candidates = []
                        for other in instances:
                            if other.instance_id == target.instance_id:
                                continue
                            if other.semantic_score(anchor, strict=True) <= 0:
                                continue
                            candidates.append(
                                (
                                    other,
                                    normalized_distance(
                                        target.bbox,
                                        other.bbox,
                                        image_width,
                                        image_height,
                                    ),
                                )
                            )
                        scores = _distance_rank_scores(
                            [distance for _, distance in candidates], expected
                        )
                        for (other, _), spatial in zip(candidates, scores):
                            if (
                                other.instance_id == inst.instance_id
                                and spatial > best_anchor_spatial
                            ):
                                best_anchor_spatial = spatial
                                best_target_id = target.instance_id
                else:
                    for target in target_candidates:
                        if target.instance_id == inst.instance_id:
                            continue
                        actual = relative_relations(inst.bbox, target.bbox)
                        spatial = relation_score(actual, expected)
                        if spatial > best_anchor_spatial:
                            best_anchor_spatial = spatial
                            best_target_id = target.instance_id
            anchor_spatial_factor = 0.4 + 0.6 * best_anchor_spatial
        else:
            anchor_spatial_factor = 0.8

        target_score = semantic_target * target_spatial_factor
        anchor_score = semantic_anchor * anchor_spatial_factor

        context_score = 0.0
        for context_entity in parsed.context:
            context_score = max(
                context_score, inst.semantic_score(context_entity) * 0.8
            )
        if inst.category in STATIC_CONTEXT_CATEGORIES:
            context_score = max(context_score, 0.6)

        role_conf = max(target_score, anchor_score, context_score)
        # Low detector confidence should keep an instance "uncertain" rather
        # than turning it into a confident distractor.
        uncertainty = min(
            1.0,
            max(0.0, 1.0 - role_conf) + 0.3 * (1.0 - inst.detection_confidence),
        )
        margin = max(0.0, config.uncertain_margin)
        borderline = (
            target_score > 0
            and abs(target_score - config.target_min_score) <= margin
        ) or (
            anchor_score > 0
            and abs(anchor_score - config.anchor_min_score) <= margin
        )
        if borderline:
            uncertainty = max(uncertainty, 0.5)
        if relation_uncertain:
            # front/behind cannot be verified from image coordinates; never
            # turn another instance into a confident distractor on that basis.
            uncertainty = max(uncertainty, 0.6)

        distractor_cutoff = (
            min(config.target_min_score, config.anchor_min_score) - margin
        )
        if not relation_uncertain and role_conf < distractor_cutoff:
            distractor_score = (1.0 - role_conf) * inst.detection_confidence
        else:
            distractor_score = 0.0

        labels: list[str] = []
        if target_score >= config.target_min_score:
            labels.append("target_candidate")
        if anchor_score >= config.anchor_min_score:
            labels.append("anchor_candidate")
        if context_score >= config.context_min_score:
            labels.append("context")
        if borderline and "uncertain" not in labels:
            labels.append("uncertain")
        if relation_uncertain and "uncertain" not in labels:
            labels.append("uncertain")
        if (
            distractor_score >= config.distractor_min_score
            and not labels
        ):
            labels.append("distractor")
        if not labels:
            labels.append("uncertain")

        roles.append(
            InstanceRole(
                instance_id=inst.instance_id,
                target_score=float(target_score),
                anchor_score=float(anchor_score),
                context_score=float(context_score),
                distractor_score=float(distractor_score),
                uncertainty=float(uncertainty),
                roles=labels,
                best_anchor_id=best_anchor_id,
                best_target_id=best_target_id,
                relation_uncertain=relation_uncertain,
            )
        )
    return roles
