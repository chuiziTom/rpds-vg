"""Token-role alignment on top of the project's rule parser.

Covers task-book requirement 7 (role mapping correctness) plus the special-token
and WordPiece handling demanded by section 6.2.
"""
from rpds.attention.token_roles import Role, encode_with_roles
from rpds.language.rule_parser import parse_instruction

CAP = "A red SUV is parked in front of a residential building, a white SUV on the left."
CAP2 = ("A white electric bicycle is parked by the sidewalk, with a white electric bicycle "
        "at the top left,a silver van on the right.")


def test_parse_roles():
    p = parse_instruction(CAP)
    assert p.parse_status == "ok"
    assert p.target.phrase.lower() == "a red suv"
    assert len(p.anchors) == 1
    assert p.anchors[0].phrase.lower() == "a white suv"
    assert p.anchors[0].relation_text.lower() == "on the left"
    assert p.anchors[0].target_relative_to_anchor == "right"  # target is right of anchor


def test_target_anchor_token_indices(tokenizer):
    p = parse_instruction(CAP)
    tr = encode_with_roles(tokenizer, p)
    assert tr.status == "ok"
    t_idx = tr.indices(Role.TARGET)
    a_idx = tr.indices(Role.ANCHOR)
    assert t_idx and a_idx
    assert not set(t_idx) & set(a_idx)
    assert any(tr.tokens[i] == "red" for i in t_idx)
    assert any(tr.tokens[i] == "white" for i in a_idx)
    r_idx = tr.indices(Role.RELATION)
    assert r_idx
    assert any(tr.tokens[i] == "left" for i in r_idx)


def test_special_tokens_are_other(tokenizer):
    p = parse_instruction(CAP)
    tr = encode_with_roles(tokenizer, p)
    assert tr.tokens[0] == "[CLS]"
    assert tr.roles[0] == Role.OTHER.value
    sep = tr.tokens.index("[SEP]")
    assert tr.roles[sep] == Role.OTHER.value


def test_repeated_phrase_gets_distinct_spans(tokenizer):
    """The same phrase as target and as anchor must map to different spans."""
    p = parse_instruction(CAP2)
    tr = encode_with_roles(tokenizer, p)
    t_idx = tr.indices(Role.TARGET)
    a_idx = tr.indices(Role.ANCHOR)
    assert t_idx and a_idx
    assert not set(t_idx) & set(a_idx)
    # the target span is the first occurrence
    t_spans = [s for s in tr.spans if s.role == Role.TARGET]
    a_spans = [s for s in tr.spans if s.role == Role.ANCHOR]
    assert t_spans and a_spans
    assert t_spans[0].start < a_spans[0].start


def test_relation_applicability_flags(tokenizer):
    ok = encode_with_roles(tokenizer, parse_instruction(CAP))
    assert ok.relation == "right"
    assert ok.relation_applicable

    unsupported = encode_with_roles(
        tokenizer, parse_instruction("A white sedan is parked, a black SUV at the top left."))
    assert unsupported.relation not in ("left", "right", "above", "below")
    assert not unsupported.relation_applicable


def test_no_anchor_instruction(tokenizer):
    p = parse_instruction("A red truck is parked on the roadside.")
    tr = encode_with_roles(tokenizer, p)
    assert not tr.relation_applicable


def test_multi_anchor_not_relation_applicable(tokenizer):
    cap = ("A white sedan is parked on the side of the road, a brown SUV above it "
           "and a black sedan on the left.")
    tr = encode_with_roles(tokenizer, parse_instruction(cap))
    assert tr.n_anchor_phrases == 2
    assert not tr.relation_applicable


def test_role_spans_are_inside_the_caption(tokenizer):
    p = parse_instruction(CAP)
    tr = encode_with_roles(tokenizer, p)
    for sp in tr.spans:
        assert 0 <= sp.start < sp.end <= len(CAP)
        assert CAP[sp.start:sp.end].lower() == sp.text.lower()


def test_token_ids_match_the_model_tokenisation(tokenizer):
    p = parse_instruction(CAP)
    tr = encode_with_roles(tokenizer, p, verify_ids=True)
    assert tr.status == "ok"
    assert tr.token_ids == tokenizer([CAP], padding="longest")["input_ids"][0]


def test_target_clause_is_not_an_anchor(tokenizer):
    p = parse_instruction(
        "A black SUV is driving in the straight lane on the left side of the road.")
    tr = encode_with_roles(tokenizer, p)
    assert not tr.relation_applicable
