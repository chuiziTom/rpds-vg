"""Local Qwen instruction parser used as a fallback for rule failures.

The model returns a compact JSON object. The schema uses
``target_relative_to_anchor`` explicitly to avoid the left/right inversion
problem; ``Anchor.relation_to_target`` is derived as its inverse.

Remote LLMs are not used here. No image is ever sent to the model.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import torch

from rpds.language.rule_parser import ATTRIBUTE_WORDS, CATEGORY_SYNONYMS
from rpds.language.schema import (
    Anchor,
    Entity,
    ParsedInstruction,
    inverse_relation,
)
from rpds.perception.instance_cache import (
    QWEN_PARSER_VERSION,
    JsonCache,
    parser_key,
)

RELATION_ALIASES = {
    "left": "left",
    "right": "right",
    "above": "above",
    "below": "below",
    "top left": "upper_left",
    "top right": "upper_right",
    "upper left": "upper_left",
    "upper right": "upper_right",
    "bottom left": "lower_left",
    "bottom right": "lower_right",
    "lower left": "lower_left",
    "lower right": "lower_right",
    "upper_left": "upper_left",
    "upper_right": "upper_right",
    "lower_left": "lower_left",
    "lower_right": "lower_right",
    "near": "near",
    "nearest": "nearest",
    "front": "front",
    "in front of": "front",
    "behind": "behind",
    "next to": "near",
}

PROMPT = """You parse UAV visual-grounding instructions.

Return ONLY a JSON object with this schema:
{{
  "target": {{"category": "...", "attributes": ["..."]}},
  "anchors": [
    {{"category": "...", "attributes": ["..."],
      "target_relative_to_anchor": "left|right|above|below|upper_left|upper_right|lower_left|lower_right|near|front|behind"}}
  ],
  "context": [{{"category": "...", "attributes": ["..."]}}],
  "confidence": 0.0
}}

Rules:
- "target_relative_to_anchor" means where the TARGET is relative to the ANCHOR.
  For "the red car to the left of the black car": target=red car,
  anchor=black car, target_relative_to_anchor="left".
- Do not invent anchors. If there is no anchor, use "anchors": [].
- Use lowercase English words.
- Do not output anything except the JSON object.

Instruction: {instruction}
"""


@dataclass
class QwenParseConfig:
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507"
    revision: str | None = None
    max_new_tokens: int = 320
    device: str = "cuda:0"


def _normalize_relation(value: str | None) -> str | None:
    if not value:
        return None
    return RELATION_ALIASES.get(str(value).strip().lower())


def _clean_attributes(values, phrase: str | None = None) -> list[str]:
    """Keep only known visual attributes.

    Qwen sometimes puts verbs or relation phrases into the attributes list
    (e.g. "parked", "above", "at the bottom right"), and sometimes leaves the
    color only in the category phrase ("white commercial vehicle"). Both are
    handled here.
    """
    cleaned: list[str] = []
    candidates = list(values or [])
    if phrase:
        candidates.append(phrase)
    for value in candidates:
        for token in re.findall(r"[a-z0-9\-]+", str(value).lower()):
            if token in ATTRIBUTE_WORDS and token not in cleaned:
                cleaned.append(token)
    return cleaned


def _normalize_category(value: str | None) -> str:
    text = (value or "").strip().lower()
    if text in CATEGORY_SYNONYMS:
        return CATEGORY_SYNONYMS[text]
    for word in re.findall(r"[a-zA-Z\-]+", text):
        if word in CATEGORY_SYNONYMS:
            return CATEGORY_SYNONYMS[word]
    return text or "object"


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text, flags=re.I).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(text[start : end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None
    return None


class QwenParser:
    def __init__(
        self,
        config: QwenParseConfig | None = None,
        cache: JsonCache | None = None,
    ) -> None:
        self.config = config or QwenParseConfig()
        self.cache = cache
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id, revision=self.config.revision
        )
        self._model = (
            AutoModelForCausalLM.from_pretrained(
                self.config.model_id,
                revision=self.config.revision,
                dtype=torch.bfloat16,
            )
            .to(self.config.device)
            .eval()
        )

    def _generate(self, instruction: str) -> str:
        self._load()
        messages = [
            {
                "role": "system",
                "content": "You are a precise instruction parser. Output JSON only.",
            },
            {
                "role": "user",
                "content": PROMPT.format(instruction=instruction),
            },
        ]
        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self.config.device)
        with torch.inference_mode():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        generated = outputs[0, inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True)

    def parse(self, instruction: str) -> ParsedInstruction:
        key = None
        if self.cache is not None:
            key = parser_key(
                instruction,
                parser_name="qwen",
                model_id=self.config.model_id,
                revision=self.config.revision,
                parser_version=QWEN_PARSER_VERSION,
            )
            cached = self.cache.get(key)
            if cached is not None:
                return _from_payload(instruction, cached, parser="qwen_cache")

        started = time.perf_counter()
        raw = self._generate(instruction)
        payload = _extract_json(raw)
        if payload is None:
            parsed = ParsedInstruction(
                raw_text=instruction,
                parse_status="unparsed",
                parse_confidence=0.0,
                parser="qwen_failed",
                parser_version=QWEN_PARSER_VERSION,
            )
        else:
            payload["_qwen_seconds"] = round(time.perf_counter() - started, 3)
            parsed = _from_payload(instruction, payload, parser="qwen")
        if self.cache is not None and key is not None and payload is not None:
            self.cache.set(key, payload)
        return parsed


def _from_payload(
    instruction: str, payload: dict, parser: str = "qwen"
) -> ParsedInstruction:
    target_payload = payload.get("target") or {}
    target = None
    if target_payload.get("category"):
        target = Entity(
            category=_normalize_category(target_payload.get("category")),
            attributes=_clean_attributes(
                target_payload.get("attributes", []),
                target_payload.get("category"),
            ),
            phrase=str(target_payload.get("category", "")),
        )
    anchors: list[Anchor] = []
    for item in payload.get("anchors", []) or []:
        if not item.get("category"):
            continue
        target_rel = _normalize_relation(item.get("target_relative_to_anchor"))
        anchors.append(
            Anchor(
                category=_normalize_category(item.get("category")),
                attributes=_clean_attributes(
                    item.get("attributes", []), item.get("category")
                ),
                phrase=str(item.get("category", "")),
                relation_to_target=inverse_relation(target_rel),
                target_relative_to_anchor=target_rel,
                relation_text=str(item.get("target_relative_to_anchor", "")),
            )
        )
    context = [
        Entity(
            category=_normalize_category(item.get("category")),
            attributes=_clean_attributes(
                item.get("attributes", []), item.get("category")
            ),
            phrase=str(item.get("category", "")),
        )
        for item in payload.get("context", []) or []
        if item.get("category")
    ]
    confidence = float(payload.get("confidence", 0.5) or 0.5)
    if target is None:
        status = "unparsed"
    elif not anchors:
        status = "no_anchor"
    elif any(a.target_relative_to_anchor for a in anchors):
        status = "ok"
    else:
        status = "ambiguous"
    return ParsedInstruction(
        raw_text=instruction,
        target=target,
        anchors=anchors,
        context=context,
        parser_version=QWEN_PARSER_VERSION,
        relations=[
            {
                "subject": "target",
                "object": f"anchor_{idx}",
                "relation": anchor.target_relative_to_anchor or "",
            }
            for idx, anchor in enumerate(anchors)
            if anchor.target_relative_to_anchor
        ],
        parse_status=status,
        parse_confidence=confidence,
        parser=parser,
    )


def parse_with_fallback(
    instruction: str,
    rule_parser,
    qwen_parser: QwenParser | None,
) -> ParsedInstruction:
    """Rules first; Qwen only when the rules are not confidently usable."""
    parsed = rule_parser(instruction)
    if parsed.parse_status == "ok" or qwen_parser is None:
        return parsed
    qwen_result = qwen_parser.parse(instruction)
    if qwen_result.parse_status in {"ok", "no_anchor"} and qwen_result.target is not None:
        return qwen_result
    return parsed
