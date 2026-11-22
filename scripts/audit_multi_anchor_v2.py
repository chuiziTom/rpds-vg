#!/usr/bin/env python3
"""Audit multi-anchor parsing on real AerialVG captions (Phase 0)."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rpds.language.rule_parser import (  # noqa: E402
    _relation_spans,
    parse_instruction,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotation",
        default=str(PROJECT_ROOT / "data/AerialVG/annotation/vg_test_odvg.jsonl"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "results/v2_phase0_multi_anchor_audit.json"),
    )
    parser.add_argument("--examples", type=int, default=10)
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in Path(args.annotation).open()
        if line.strip()
    ]
    multi = [
        record
        for record in records
        if len(record.get("grounding", {}).get("regions", [])) >= 3
    ]
    status = Counter()
    attachments = Counter()
    total_anchors = 0
    anchors_with_relation = 0
    more_relations_than_spans = 0
    shared_cue_cases = 0
    examples = []

    for record in multi:
        caption = record["grounding"]["caption"]
        parsed = parse_instruction(caption)
        status[parsed.parse_status] += 1
        spans = _relation_spans(caption)
        anchors = parsed.anchors
        total_anchors += len(anchors)
        with_relation = [anchor for anchor in anchors if anchor.relation_to_target]
        anchors_with_relation += len(with_relation)
        for anchor in anchors:
            attachments[anchor.relation_attachment or "none"] += 1
        if len(with_relation) > len(spans):
            more_relations_than_spans += 1
        cues = [anchor.relation_text for anchor in with_relation if anchor.relation_text]
        if len(cues) != len(set(cues)):
            shared_cue_cases += 1
        if len(examples) < args.examples and len(anchors) >= 2:
            examples.append(
                {
                    "caption": caption,
                    "target": parsed.target.phrase if parsed.target else None,
                    "num_gt_regions": len(record["grounding"]["regions"]),
                    "relation_spans": [span[3] for span in spans],
                    "anchors": [
                        {
                            "phrase": anchor.phrase,
                            "relation_to_target": anchor.relation_to_target,
                            "target_relative_to_anchor": anchor.target_relative_to_anchor,
                            "attachment": anchor.relation_attachment,
                            "cue": anchor.relation_text,
                            "geometry_supported": anchor.relation_geometry_supported,
                        }
                        for anchor in anchors
                    ],
                    "parse_status": parsed.parse_status,
                }
            )

    summary = {
        "test_records": len(records),
        "multi_anchor_records": len(multi),
        "parse_status": dict(status),
        "total_parsed_anchors": total_anchors,
        "anchors_with_relation": anchors_with_relation,
        "relation_attachment_counts": dict(attachments),
        "records_with_more_relations_than_spans": more_relations_than_spans,
        "records_with_shared_cue_text": shared_cue_cases,
        "examples": examples,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}, indent=2))
    print("=== examples")
    for example in examples:
        print("-" * 90)
        print(example["caption"])
        print(
            "  target:",
            example["target"],
            "| GT regions:",
            example["num_gt_regions"],
            "| spans:",
            example["relation_spans"],
            "| status:",
            example["parse_status"],
        )
        for anchor in example["anchors"]:
            print(
                f"   {anchor['phrase']!r}: rel_to_target={anchor['relation_to_target']} "
                f"target_rel={anchor['target_relative_to_anchor']} "
                f"attachment={anchor['attachment']} cue={anchor['cue']!r} "
                f"geometry={anchor['geometry_supported']}"
            )
    print(f"[written] {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
