#!/usr/bin/env python3
"""Prepare reproducible, task-balanced SSV2 subsets for staged Qwen-VL experiments."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "symmetric_instructions_multitask"
OUTPUT = ROOT / "qwen_staged_experiments"
TASKS = (
    "action_recognition",
    "direction_judgment",
    "frame_order_identification",
    "symmetric_pair_comparison",
)
SIZES = {"smoke_100": {"train": 100, "validation": 50}, "medium_500": {"train": 500, "validation": 250}}
TASK_WEIGHTS = {"action_recognition": 0.50, "direction_judgment": 0.20,
                "frame_order_identification": 0.20, "symmetric_pair_comparison": 0.10}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def allocate(total: int) -> dict[str, int]:
    counts = {task: int(total * weight) for task, weight in TASK_WEIGHTS.items()}
    counts["action_recognition"] += total - sum(counts.values())
    return counts


def sample_stratified(rows: list[dict[str, Any]], task: str, target: int, rng: random.Random) -> list[dict[str, Any]]:
    candidates = [row for row in rows if row["task_type"] == task]
    if len(candidates) < target:
        raise ValueError(f"Need {target} {task} records but only have {len(candidates)}")

    if task == "frame_order_identification":
        grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in candidates:
            source_id = row["source_video_id"]
            order = row["id"].rsplit("_", 1)[-1]
            grouped[source_id][order] = row
        complete_pairs = [pair for pair in grouped.values() if set(pair) == {"forward", "reversed"}]
        rng.shuffle(complete_pairs)
        pair_count = target // 2
        if target % 2:
            raise ValueError("Frame-order targets must be even to preserve forward/reversed pairs")
        if len(complete_pairs) < pair_count:
            raise ValueError(f"Need {pair_count} temporal pairs but only have {len(complete_pairs)}")
        selected = [row for pair in complete_pairs[:pair_count] for row in pair.values()]
        return selected

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        key = row.get("pair_id", "")
        if "pair_role" in row:
            key += ":" + row["pair_role"]
        if "action_template" in row:
            key += ":" + row["action_template"]
        buckets[key].append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    # Round-robin across action classes/pairs so subsets retain broad coverage.
    selected: list[dict[str, Any]] = []
    keys = list(buckets)
    rng.shuffle(keys)
    cursor = 0
    while len(selected) < target:
        key = keys[cursor % len(keys)]
        if buckets[key]:
            selected.append(buckets[key].pop())
        cursor += 1
        if cursor > target * max(1, len(keys)) * 3 and len(selected) < target:
            raise RuntimeError(f"Could not fill {task} target")
    return selected


def main() -> None:
    seed = 42
    outputs: dict[str, Any] = {}
    for subset_name, sizes in SIZES.items():
        subset_dir = OUTPUT / subset_name
        split_report = {}
        for split, size in sizes.items():
            rows = read_jsonl(SOURCE / f"{split}.jsonl")
            rng = random.Random(seed + size + (0 if split == "train" else 10000))
            quotas = allocate(size)
            selected: list[dict[str, Any]] = []
            counts = {}
            for task in TASKS:
                task_rows = sample_stratified(rows, task, quotas[task], rng)
                selected.extend(task_rows)
                counts[task] = len(task_rows)
            rng.shuffle(selected)
            ids = [row["id"] for row in selected]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate IDs in {subset_name}/{split}")
            out_path = subset_dir / f"{split}.jsonl"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as stream:
                for row in selected:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            split_report[split] = {"target": size, "written": len(selected), "task_counts": counts,
                                   "output": str(out_path)}
        outputs[subset_name] = split_report

    plan = {
        "hardware": {"gpu": "NVIDIA GeForce RTX 4090", "vram_gb": 24},
        "experiments": [
            {
                "name": "smoke_100",
                "model": "Qwen/Qwen2-VL-2B-Instruct",
                "method": "LoRA (or full fine-tune only if memory allows)",
                "train_samples": 100,
                "purpose": "Validate video decoding, frame-order reversal, task prompts, and two-video collation",
                "initial_video_settings": {"fps_max_frames": 8, "video_max_pixels": 448 * 448, "per_device_train_batch_size": 1,
                                           "gradient_accumulation_steps": 4, "bf16": True},
                "data": outputs["smoke_100"],
            },
            {
                "name": "medium_500",
                "model": "Qwen/Qwen3-VL-4B-Instruct",
                "method": "LoRA",
                "train_samples": 500,
                "purpose": "Evaluate multi-task learning and task-wise validation metrics",
                "initial_video_settings": {"fps_max_frames": 8, "video_max_pixels": 448 * 448, "per_device_train_batch_size": 1,
                                           "gradient_accumulation_steps": 8, "bf16": True},
                "data": outputs["medium_500"],
            },
            {
                "name": "formal",
                "model": "Qwen/Qwen3-VL-8B-Instruct",
                "method": "QLoRA (4-bit NF4, double quantization, bf16 compute)",
                "train_samples": 3405,
                "purpose": "Formal multi-task experiment; checkpoint selection on validation only and one final test evaluation",
                "initial_video_settings": {"fps_max_frames": 8, "video_max_pixels": 448 * 448, "per_device_train_batch_size": 1,
                                           "gradient_accumulation_steps": 16, "bf16": True},
                "data": {"train": str(SOURCE / "train.jsonl"), "validation": str(SOURCE / "validation.jsonl"),
                         "test": str(SOURCE / "test.jsonl")},
            },
        ],
        "oom_fallbacks_in_order": [
            {"fps_max_frames": 4, "video_max_pixels": 224 * 224, "per_device_train_batch_size": 1},
            {"model": "Qwen/Qwen2-VL-2B-Instruct", "method": "LoRA"},
        ],
        "sampling": {"seed": seed, "task_weights": TASK_WEIGHTS,
                     "temporal_pairs_kept_together": True,
                     "comparison_records_keep_both_ordered_video_paths": True},
        "important": [
            "No trainer-specific command is emitted because this workspace does not specify a Qwen-VL training framework.",
            "Before training, adapt the videos:[path_a,path_b] comparison records to the selected trainer's multi-video schema.",
            "Do not use test split for training or model selection.",
            "Check task_type on every record and report metrics separately by task.",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "experiment_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"subsets": outputs, "plan": str(OUTPUT / "experiment_plan.json")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
