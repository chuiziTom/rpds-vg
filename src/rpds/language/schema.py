"""Structured instruction schema shared by rule/Qwen parsers and role assignment.

Relation convention (important):
  * ``Anchor.relation_to_target`` describes where the **anchor** is relative to
    the **target**.
  * ``Anchor.target_relative_to_anchor`` describes where the **target** is
    relative to the **anchor**.

For "Find the red car to the left of the black car":
  target = red car, anchor = black car, target is left of anchor,
  so ``target_relative_to_anchor = "left"`` and
  ``relation_to_target = "right"``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Entity:
    category: str
    attributes: list[str] = field(default_factory=list)
    phrase: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Anchor(Entity):
    relation_to_target: str | None = None
    target_relative_to_anchor: str | None = None
    relation_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedInstruction:
    raw_text: str
    target: Entity | None = None
    anchors: list[Anchor] = field(default_factory=list)
    context: list[Entity] = field(default_factory=list)
    relations: list[dict[str, str]] = field(default_factory=list)
    parse_status: str = "unparsed"  # ok | no_anchor | ambiguous | unparsed
    parse_confidence: float = 0.0
    parser: str = "rule"

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "target": self.target.to_dict() if self.target else None,
            "anchors": [a.to_dict() for a in self.anchors],
            "context": [c.to_dict() for c in self.context],
            "relations": self.relations,
            "parse_status": self.parse_status,
            "parse_confidence": self.parse_confidence,
            "parser": self.parser,
        }


INVERSE_RELATION = {
    "left": "right",
    "right": "left",
    "above": "below",
    "below": "above",
    "upper_left": "lower_right",
    "upper_right": "lower_left",
    "lower_left": "upper_right",
    "lower_right": "upper_left",
    "front": "behind",
    "behind": "front",
    "near": "near",
    "nearest": "nearest",
}


def inverse_relation(relation: str | None) -> str | None:
    if relation is None:
        return None
    return INVERSE_RELATION.get(relation, relation)
