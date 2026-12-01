"""Map the parsed instruction onto BERT WordPiece roles.

Reuses the project's existing parser (:mod:`rpds.language.rule_parser`) and
schema (:mod:`rpds.language.schema`); this module only adds the *token* layer
that the attention instrumentation needs.

The parser returns phrases as strings, so each phrase is located in the raw
caption by a cursor-based search that also handles repeated phrases (e.g.
"a white electric bicycle" appearing as both target and anchor): a phrase is
matched to the earliest caption occurrence that does not overlap a span already
claimed by another role.

Nothing here uses ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from ..language.schema import ParsedInstruction

SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"}

#: relations the R0.1 prior supports (target frame)
SUPPORTED_RELATIONS = ("left", "right", "above", "below")


class Role(str, Enum):
    TARGET = "Target"
    ANCHOR = "Anchor"
    RELATION = "Relation"
    CONTEXT = "Context"
    OTHER = "Other"


_ROLE_PRIORITY = {
    Role.RELATION: 4,
    Role.ANCHOR: 3,
    Role.TARGET: 2,
    Role.CONTEXT: 1,
    Role.OTHER: 0,
}


@dataclass
class Span:
    start: int
    end: int
    role: Role
    text: str = ""


@dataclass
class TokenRoles:
    caption: str
    token_ids: List[int] = field(default_factory=list)
    tokens: List[str] = field(default_factory=list)
    roles: List[str] = field(default_factory=list)
    offsets: List[Tuple[int, int]] = field(default_factory=list)
    spans: List[Span] = field(default_factory=list)
    status: str = "ok"
    parse_status: str = "ok"
    relation: Optional[str] = None
    n_anchor_phrases: int = 0

    # ---- index helpers -------------------------------------------------- #
    def indices(self, *roles: Role) -> List[int]:
        want = {r.value for r in roles}
        return [i for i, r in enumerate(self.roles) if r in want]

    @property
    def n_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def has_roles(self) -> bool:
        return bool(self.indices(Role.TARGET)) and bool(self.indices(Role.ANCHOR))

    @property
    def relation_applicable(self) -> bool:
        """Single anchor + explicit supported direction + usable role tokens."""
        return (self.n_anchor_phrases == 1
                and self.relation in SUPPORTED_RELATIONS
                and self.has_roles)

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for r in self.roles:
            out[r] = out.get(r, 0) + 1
        return out

    def to_dict(self) -> dict:
        return {"caption": self.caption, "tokens": self.tokens, "roles": self.roles,
                "status": self.status, "relation": self.relation,
                "n_anchor_phrases": self.n_anchor_phrases}


# --------------------------------------------------------------------------- #
def _find_span(caption: str, phrase: str, used: Sequence[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    """Earliest non-overlapping occurrence of ``phrase`` in ``caption``."""
    if not phrase:
        return None
    low_cap = caption.lower()
    low = phrase.strip().lower()
    if not low:
        return None
    starts = []
    i = low_cap.find(low)
    while i >= 0:
        starts.append(i)
        i = low_cap.find(low, i + 1)
        if len(starts) > 20:
            break
    for s in starts:
        e = s + len(low)
        if not any(s < ue and us < e for us, ue in used):
            return s, e
    return (starts[0], starts[0] + len(low)) if starts else None


def build_role_spans(caption: str, parsed: ParsedInstruction) -> Tuple[List[Span], str]:
    """Turn the parser output into character spans with roles."""
    spans: List[Span] = []
    used: List[Tuple[int, int]] = []

    # ---------------- target first (it is the first clause) -------------- #
    if parsed.target is not None and parsed.target.phrase:
        loc = _find_span(caption, parsed.target.phrase, used)
        if loc:
            used.append(loc)
            spans.append(Span(loc[0], loc[1], Role.TARGET, parsed.target.phrase))

    # ---------------- anchors + their relation expressions --------------- #
    for anchor in parsed.anchors:
        loc = _find_span(caption, anchor.phrase, used)
        if loc:
            used.append(loc)
            spans.append(Span(loc[0], loc[1], Role.ANCHOR, anchor.phrase))
        rel_text = anchor.relation_text or ""
        if rel_text:
            loc = _find_span(caption, rel_text, used)
            if loc:
                used.append(loc)
                spans.append(Span(loc[0], loc[1], Role.RELATION, rel_text))
    status = "ok"
    if parsed.target is not None and parsed.target.phrase and not any(
            s.role == Role.TARGET for s in spans):
        status = "target_not_located"
    if parsed.anchors and not any(s.role == Role.ANCHOR for s in spans):
        status = "anchor_not_located" if status == "ok" else status
    return spans, status


def encode_with_roles(tokenizer, parsed: ParsedInstruction, max_text_len: int = 256,
                      verify_ids: bool = True) -> TokenRoles:
    """Tokenise ``parsed.raw_text`` and attach a role to every WordPiece."""
    caption = parsed.raw_text
    out = TokenRoles(caption=caption)
    out.parse_status = parsed.parse_status
    out.n_anchor_phrases = len(parsed.anchors)
    out.relation = (parsed.anchors[0].target_relative_to_anchor
                    if len(parsed.anchors) == 1 else None)

    enc = tokenizer([caption], padding="longest", return_tensors="pt",
                    return_offsets_mapping=True)
    ids = enc["input_ids"][0].tolist()
    offsets = [tuple(int(v) for v in o) for o in enc["offset_mapping"][0].tolist()]

    if verify_ids:
        ref = tokenizer([caption], padding="longest", return_tensors="pt")["input_ids"][0].tolist()
        if ref != ids:
            out.status = "tokenizer_mismatch"
            out.token_ids, out.offsets = ids, offsets
            out.tokens = tokenizer.convert_ids_to_tokens(ids)
            out.roles = [Role.OTHER.value] * len(ids)
            return out

    if len(ids) > max_text_len:
        ids, offsets = ids[:max_text_len], offsets[:max_text_len]
        out.status = "truncated"

    out.token_ids, out.offsets = ids, offsets
    out.tokens = tokenizer.convert_ids_to_tokens(ids)

    spans, loc_status = build_role_spans(caption, parsed)
    out.spans = spans
    if out.status == "ok" and loc_status != "ok":
        out.status = loc_status

    roles: List[str] = []
    for tok, (a, b) in zip(out.tokens, offsets):
        if tok in SPECIAL_TOKENS or a == b:
            roles.append(Role.OTHER.value)
            continue
        best_role, best_ov = Role.OTHER, 0
        for sp in spans:
            ov = min(b, sp.end) - max(a, sp.start)
            if ov <= 0:
                continue
            if ov > best_ov or (ov == best_ov and _ROLE_PRIORITY[sp.role] > _ROLE_PRIORITY[best_role]):
                best_role, best_ov = sp.role, ov
        roles.append(best_role.value)

    # tokens inside the target clause that carry no role are Context, pure
    # punctuation / special tokens stay Other
    out.roles = roles
    return out
