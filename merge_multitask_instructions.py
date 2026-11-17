#!/usr/bin/env python3
"""Merge SSV2 task-specific JSONL files into split-wise multitask JSONL files."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

TASK_FILES = {
    "action_recognition": "{split}.jsonl",
    "direction_judgment": "{split}_direction.jsonl",
    "frame_order_identification": "{split}_temporal_order.jsonl",
    "symmetric_pair_comparison": "{split}_pair_comparison.jsonl",
}


def load_jsonl(path: Path, task_type: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            # Original recognition rows did not have task_type; set it consistently.
            existing = record.get("task_type")
            if existing is not None and existing != task_type:
                raise ValueError(
                    f"{path}:{line_number}: task_type={existing!r}, expected {task_type!r}"
                )
            record["task_type"] = task_type
            records.append(record)
    return records


def merge_split(source_dir: Path, output_dir: Path, split: str, seed: int) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    task_counts: Counter[str] = Counter()
    for task_type, filename_template in TASK_FILES.items():
        path = source_dir / filename_template.format(split=split)
        task_records = load_jsonl(path, task_type)
        records.extend(task_records)
        task_counts[task_type] = len(task_records)

    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate sample IDs found in merged {split} set")

    random.Random(seed).shuffle(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.jsonl"
    with output_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "split": split,
        "total": len(records),
        "task_counts": dict(task_counts),
        "output": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parent
    parser.add_argument("--source-dir", type=Path, default=default_root / "symmetric_instructions_agentic")
    parser.add_argument("--output-dir", type=Path, default=default_root / "symmetric_instructions_multitask")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    reports = [
        merge_split(args.source_dir, args.output_dir, split, args.seed + index)
        for index, split in enumerate(("train", "validation", "test"))
    ]
    manifest = {
        "dataset": "Something-Something V2 symmetric action multitask instructions",
        "task_types": list(TASK_FILES),
        "shuffle_seed": args.seed,
        "task_balance_note": "Records are merged at their generated counts without oversampling or weighting.",
        "video_schema_note": "Single-video tasks use video; symmetric pair comparison uses videos with two ordered video paths.",
        "splits": reports,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
