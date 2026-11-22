"""Deterministic rule parser for AerialVG-style instructions.

The parser is deliberately conservative. It handles the common "target +
anchor(s) + spatial relation" templates and marks anything else as
``ambiguous``/``unparsed`` so that the local Qwen parser can take over. It never
guesses a relation that is not explicitly present in the text.
"""
from __future__ import annotations

import re

from rpds.language.schema import (
    Anchor,
    Entity,
    ParsedInstruction,
    inverse_relation,
)

# Fine-grained categories the detector vocabulary can cover.
CATEGORY_SYNONYMS = {
    "car": "car",
    "sedan": "car",
    "taxi": "car",
    "suv": "suv",
    "van": "van",
    "truck": "truck",
    "pickup": "truck",
    "commercial vehicle": "truck",
    "vehicle": "truck",
    "trailer": "truck",
    "tanker": "truck",
    "bus": "bus",
    "coach": "bus",
    "person": "person",
    "people": "person",
    "pedestrian": "person",
    "man": "person",
    "woman": "person",
    "child": "person",
    "baby": "person",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "tricycle": "motorcycle",
    "building": "building",
    "house": "building",
    "tree": "tree",
    "road": "road",
    "street": "road",
    "ground": "ground",
    "parking lot": "parking lot",
    "lane": "lane",
    "sidewalk": "sidewalk",
    "intersection": "intersection",
    "field": "field",
    "grass": "grass",
}

MOVABLE_CATEGORIES = {
    "car",
    "suv",
    "van",
    "truck",
    "bus",
    "person",
    "bicycle",
    "motorcycle",
}

ATTRIBUTE_WORDS = {
    "red",
    "white",
    "black",
    "blue",
    "silver",
    "grey",
    "gray",
    "yellow",
    "green",
    "orange",
    "brown",
    "gold",
    "pink",
    "purple",
    "dark",
    "light",
    "small",
    "large",
    "big",
    "tiny",
    "white-topped",
    "red-topped",
    "black-topped",
    "silver-topped",
    "blue-topped",
    "residential",
    "empty",
}

DETERMINERS = {"a", "an", "the", "this", "that", "these", "those"}

# Longest phrases first so "at the top left" wins over "left".
RELATION_PATTERNS = [
    (re.compile(r"\bat\s+the\s+top\s+left\b", re.I), "upper_left"),
    (re.compile(r"\bat\s+the\s+top\s+right\b", re.I), "upper_right"),
    (re.compile(r"\bat\s+the\s+bottom\s+left\b", re.I), "lower_left"),
    (re.compile(r"\bat\s+the\s+bottom\s+right\b", re.I), "lower_right"),
    (re.compile(r"\btop\s+left\b", re.I), "upper_left"),
    (re.compile(r"\btop\s+right\b", re.I), "upper_right"),
    (re.compile(r"\bbottom\s+left\b", re.I), "lower_left"),
    (re.compile(r"\bbottom\s+right\b", re.I), "lower_right"),
    (re.compile(r"\bto\s+the\s+left\s+of\b", re.I), "left"),
    (re.compile(r"\bto\s+the\s+right\s+of\b", re.I), "right"),
    (re.compile(r"\bleft\s+of\b", re.I), "left"),
    (re.compile(r"\bright\s+of\b", re.I), "right"),
    (re.compile(r"\bon\s+the\s+left\b", re.I), "left"),
    (re.compile(r"\bon\s+the\s+right\b", re.I), "right"),
    (re.compile(r"\bin\s+front\s+of\b", re.I), "front"),
    (re.compile(r"\bbehind\b", re.I), "behind"),
    (re.compile(r"\bnext\s+to\b", re.I), "near"),
    (re.compile(r"\bnear\b", re.I), "near"),
    (re.compile(r"\babove\b", re.I), "above"),
    (re.compile(r"\bbelow\b", re.I), "below"),
]

_CATEGORY_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(CATEGORY_SYNONYMS, key=len, reverse=True)) + r")\b",
    re.I,
)
_WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z\-]*")
_PREFIX_PATTERN = re.compile(
    r"^\s*object\s*:\s*(?P<target>[^<\[]+?)\s*<(?P<relation>[^>]+)>\s*\[(?P<body>.*)\]\s*$",
    re.I | re.S,
)


def _entity_from_phrase(phrase: str) -> Entity:
    match = _CATEGORY_PATTERN.search(phrase)
    if match:
        category = CATEGORY_SYNONYMS[match.group(0).lower()]
        start, attributes = _expand_phrase(phrase, match.start(), match.end())
        return Entity(
            category=category,
            attributes=attributes,
            phrase=phrase[start:].strip(),
        )
    words = re.findall(r"[a-zA-Z\-]+", phrase.lower())
    return Entity(
        category=words[-1] if words else "object",
        attributes=[],
        phrase=phrase.strip(),
    )


def _same_entity(left: Entity, right: Entity) -> bool:
    left_tokens = set(re.findall(r"[a-z0-9]+", left.phrase.lower()))
    right_tokens = set(re.findall(r"[a-z0-9]+", right.phrase.lower()))
    return left.category == right.category and bool(left_tokens & right_tokens)


def _relation_in(text: str) -> tuple[str | None, str | None]:
    for pattern, relation in RELATION_PATTERNS:
        match = pattern.search(text)
        if match:
            return relation, match.group(0)
    return None, None


def _expand_phrase(text: str, start: int, end: int) -> tuple[int, list[str]]:
    """Expand a category mention leftwards over attributes and a determiner."""
    prefix = text[:start]
    words = list(_WORD_PATTERN.finditer(prefix))
    attributes: list[str] = []
    new_start = start
    for word_match in reversed(words[-4:]):
        word = word_match.group(0).lower()
        if word in ATTRIBUTE_WORDS:
            attributes.insert(0, word)
            new_start = word_match.start()
        elif word in DETERMINERS:
            new_start = word_match.start()
            break
        else:
            break
    return new_start, attributes


def _mentions(text: str) -> list[dict]:
    mentions = []
    occupied_until = -1
    for match in _CATEGORY_PATTERN.finditer(text):
        if match.start() < occupied_until:
            continue
        raw = match.group(0).lower()
        category = CATEGORY_SYNONYMS[raw]
        start, attributes = _expand_phrase(text, match.start(), match.end())
        phrase = text[start : match.end()].strip()
        mentions.append(
            {
                "start": start,
                "end": match.end(),
                "category": category,
                "attributes": attributes,
                "phrase": phrase,
                "is_object": category in MOVABLE_CATEGORIES,
            }
        )
        occupied_until = match.end()
    return mentions


def _parse_prefix(text: str, match: re.Match) -> ParsedInstruction:
    """Parse the ``Object:<target><relation>[<caption>]`` annotation format.

    In this format the bracketed caption usually starts with the *anchor*
    object, while the prefix supplies the target and its relation to that
    anchor. This is still instruction text, not a GT box.
    """
    target = _entity_from_phrase(match.group("target").strip())
    relation_text = match.group("relation").strip()
    relation, cue = _relation_in(relation_text)
    body_parsed = parse_instruction(match.group("body").strip())

    parsed = ParsedInstruction(raw_text=text, parser="rule_prefix", target=target)
    parsed.context = list(body_parsed.context)
    anchors: list[Anchor] = []
    # The first object in the bracketed caption is the reference/anchor; the
    # prefix supplies the target and its relation to that anchor.
    if body_parsed.target is not None:
        anchors.append(
            Anchor(
                category=body_parsed.target.category,
                attributes=body_parsed.target.attributes,
                phrase=body_parsed.target.phrase,
                relation_to_target=inverse_relation(relation),
                target_relative_to_anchor=relation,
                relation_text=cue or relation_text,
            )
        )
    anchors.extend(
        anchor
        for anchor in body_parsed.anchors
        if not _same_entity(
            Entity(anchor.category, anchor.attributes, anchor.phrase), target
        )
    )

    deduped: list[Anchor] = []
    seen: set[tuple] = set()
    for anchor in anchors:
        key = (anchor.category, tuple(sorted(anchor.attributes)), anchor.phrase.lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(anchor)
    parsed.anchors = deduped
    if relation is not None:
        parsed.relations.append(
            {"subject": "target", "object": "anchor_0", "relation": relation}
        )
    parsed.parse_status = "ok" if relation is not None else "ambiguous"
    parsed.parse_confidence = 0.9 if relation is not None else 0.6
    return parsed


def parse_instruction(text: str) -> ParsedInstruction:
    text = (text or "").strip()
    parsed = ParsedInstruction(raw_text=text, parser="rule")
    if not text:
        return parsed

    prefix_match = _PREFIX_PATTERN.match(text)
    if prefix_match:
        return _parse_prefix(text, prefix_match)

    mentions = _mentions(text)
    object_mentions = [m for m in mentions if m["is_object"]]
    if not object_mentions:
        parsed.parse_status = "unparsed"
        parsed.parse_confidence = 0.0
        return parsed

    target_mention = object_mentions[0]
    parsed.target = Entity(
        category=target_mention["category"],
        attributes=target_mention["attributes"],
        phrase=target_mention["phrase"],
    )
    parsed.context = [
        Entity(
            category=m["category"],
            attributes=m["attributes"],
            phrase=m["phrase"],
        )
        for m in mentions
        if m is not target_mention and not m["is_object"]
    ]

    anchors: list[Anchor] = []
    mention_index = {id(m): i for i, m in enumerate(mentions)}
    for idx, mention in enumerate(object_mentions[1:]):
        # Use the immediately preceding mention (object *or* context) so a
        # relation belonging to a context phrase cannot leak onto the anchor.
        mi = mention_index[id(mention)]
        prev_end = mentions[mi - 1]["end"] if mi > 0 else 0
        next_start = mentions[mi + 1]["start"] if mi + 1 < len(mentions) else len(text)
        pre_text = text[prev_end : mention["start"]]
        post_text = text[mention["end"] : next_start]

        pre_relation, pre_cue = _relation_in(pre_text)
        post_relation, post_cue = _relation_in(post_text)
        if pre_relation is not None:
            # "target to the left of anchor": target relative to anchor.
            target_rel = pre_relation
            anchor_rel = inverse_relation(pre_relation)
            cue = pre_cue
        elif post_relation is not None:
            # "anchor on the left": anchor relative to target.
            anchor_rel = post_relation
            target_rel = inverse_relation(post_relation)
            cue = post_cue
        else:
            anchor_rel = None
            target_rel = None
            cue = None

        anchor = Anchor(
            category=mention["category"],
            attributes=mention["attributes"],
            phrase=mention["phrase"],
            relation_to_target=anchor_rel,
            target_relative_to_anchor=target_rel,
            relation_text=cue,
        )
        anchors.append(anchor)
        if anchor_rel is not None:
            parsed.relations.append(
                {
                    "subject": "target",
                    "object": f"anchor_{len(anchors) - 1}",
                    "relation": target_rel or "",
                }
            )

    parsed.anchors = anchors
    if not anchors:
        parsed.parse_status = "no_anchor"
        parsed.parse_confidence = 0.8
    elif any(a.relation_to_target for a in anchors):
        parsed.parse_status = "ok"
        # More anchors with explicit relations increases confidence slightly.
        explicit = sum(1 for a in anchors if a.relation_to_target)
        parsed.parse_confidence = min(0.6 + 0.1 * explicit, 0.95)
    else:
        parsed.parse_status = "ambiguous"
        parsed.parse_confidence = 0.5
    return parsed
