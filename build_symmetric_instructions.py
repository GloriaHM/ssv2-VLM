#!/usr/bin/env python3
"""Filter direction-opposed Something-Something V2 classes into ShareGPT JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any


# Curated inverse-direction and contrasting-outcome classes from SSV2.
SYMMETRIC_PAIRS = {
    "horizontal_push": (
        "pushing something from left to right",
        "pushing something from right to left",
    ),
    "horizontal_pull": (
        "pulling something from left to right",
        "pulling something from right to left",
    ),
    "vertical_move": (
        "moving something up",
        "moving something down",
    ),
    "camera_horizontal_pan": (
        "turning the camera left while filming something",
        "turning the camera right while filming something",
    ),
    "camera_vertical_tilt": (
        "turning the camera upwards while filming something",
        "turning the camera downwards while filming something",
    ),
    "camera_depth_move": (
        "moving something towards the camera",
        "moving something away from the camera",
    ),
    "relative_distance": (
        "moving something closer to something",
        "moving something away from something",
    ),
    "object_pair_distance": (
        "moving something and something closer to each other",
        "moving something and something away from each other",
    ),
    "drop_front_back": (
        "dropping something in front of something",
        "dropping something behind something",
    ),
    "put_front_back": (
        "putting something in front of something",
        "putting something behind something",
    ),
    "hold_front_back": (
        "holding something in front of something",
        "holding something behind something",
    ),
    "open_close": ("opening something", "closing something"),
    "fold_unfold": ("folding something", "unfolding something"),
    "cover_uncover": (
        "covering something with something",
        "uncovering something",
    ),
    "pour_into_out": (
        "pouring something into something",
        "pouring something out of something",
    ),
    "pretend_open_close": (
        "pretending to open something without actually opening it",
        "pretending to close something without actually closing it",
    ),
    "throw_catch_fall": (
        "throwing something in the air and catching it",
        "throwing something in the air and letting it fall",
    ),
    "poke_stack_collapse": (
        "poking a stack of something so the stack collapses",
        "poking a stack of something without the stack collapsing",
    ),
    "move_fall_outcome": (
        "moving something across a surface until it falls down",
        "moving something across a surface without it falling down",
    ),
    "push_fall_outcome": (
        "pushing something so that it falls off the table",
        "pushing something so that it almost falls off but doesn't",
    ),
    "lift_drop_outcome": (
        "lifting up one end of something, then letting it drop down",
        "lifting up one end of something without letting it drop down",
    ),
    "plug_remove_outcome": (
        "plugging something into something",
        "plugging something into something but pulling it right out as you remove your hand",
    ),
    "poke_move_outcome": (
        "poking something so it slightly moves",
        "poking something so lightly that it doesn't or almost doesn't move",
    ),
    "fall_speed_contrast": (
        "something falling like a feather or paper",
        "something falling like a rock",
    ),
    "pull_stretch_outcome": (
        "pulling two ends of something but nothing happens",
        "pulling two ends of something so that it gets stretched",
    ),
}

DIRECTION_LABELS = {
    "pushing something from left to right": "从左向右",
    "pushing something from right to left": "从右向左",
    "pulling something from left to right": "从左向右",
    "pulling something from right to left": "从右向左",
    "moving something up": "向上",
    "moving something down": "向下",
    "turning the camera left while filming something": "向左转动",
    "turning the camera right while filming something": "向右转动",
    "turning the camera upwards while filming something": "向上转动",
    "turning the camera downwards while filming something": "向下转动",
    "moving something towards the camera": "朝摄像机方向",
    "moving something away from the camera": "远离摄像机",
    "moving something closer to something": "靠近另一个物体",
    "moving something away from something": "远离另一个物体",
    "moving something and something closer to each other": "两个物体相互靠近",
    "moving something and something away from each other": "两个物体相互远离",
    "dropping something in front of something": "放在前方",
    "dropping something behind something": "放在后方",
    "putting something in front of something": "放在前方",
    "putting something behind something": "放在后方",
    "holding something in front of something": "位于前方",
    "holding something behind something": "位于后方",
}

REVERSAL_SAMPLE_COUNTS = {"train": 200, "validation": 29, "test": 32}
PAIR_COMPARISON_COUNTS = {"train": 5, "validation": 1, "test": 1}


def normalize_template(template: str) -> str:
    """Normalize annotations and test-answer templates for lookup."""
    template = template.replace("[", "").replace("]", "")
    template = re.sub(r"\s+", " ", template)
    return template.strip().lower()


def load_annotations(labels_dir: Path, split: str) -> list[dict[str, Any]]:
    with (labels_dir / f"{split}.json").open(encoding="utf-8") as stream:
        return json.load(stream)


def load_test_answers(labels_dir: Path) -> dict[str, str]:
    answers: dict[str, str] = {}
    with (labels_dir / "test-answers.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream, delimiter=";"):
            if len(row) >= 2:
                answers[row[0].strip()] = row[1].strip()
    return answers


def make_template_to_pair() -> dict[str, tuple[str, str]]:
    lookup: dict[str, tuple[str, str]] = {}
    for pair_id, templates in SYMMETRIC_PAIRS.items():
        for template in templates:
            key = normalize_template(template)
            if key in lookup:
                raise ValueError(f"Template appears in multiple symmetric pairs: {template}")
            lookup[key] = (pair_id, template)
    return lookup


def export_split(
    split: str,
    labels_dir: Path,
    video_dir: Path,
    output_path: Path,
    template_lookup: dict[str, tuple[str, str]],
    answer_mode: str,
    template_quotas: dict[str, int],
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    annotations = load_annotations(labels_dir, split)
    test_answers = load_test_answers(labels_dir) if split == "test" else {}
    counts: Counter[str] = Counter()
    template_counts: Counter[str] = Counter()
    missing_videos: list[str] = []
    candidates: dict[str, list[tuple[dict[str, Any], str, tuple[str, str]]]] = {}

    for annotation in annotations:
        video_id = str(annotation["id"])
        template = annotation.get("template")
        if template is None and split == "test":
            template = test_answers.get(video_id)
        if not template:
            continue

        normalized = normalize_template(template)
        pair_info = template_lookup.get(normalized)
        if pair_info is None:
            continue

        video_path = video_dir / f"{video_id}.webm"
        if not video_path.is_file():
            missing_videos.append(video_id)
            continue
        candidates.setdefault(normalized, []).append((annotation, str(video_path.resolve()), pair_info))

    rng = random.Random(seed)
    selected: list[tuple[dict[str, Any], str, tuple[str, str]]] = []
    shortages: dict[str, int] = {}
    for template, examples in sorted(candidates.items()):
        rng.shuffle(examples)
        quota = template_quotas.get(template, 0)
        if len(examples) < quota:
            shortages[template] = quota - len(examples)
        selected.extend((annotation, video_path, pair_info)
                        for annotation, video_path, pair_info in examples[:quota])

    rng.shuffle(selected)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    with output_path.open("w", encoding="utf-8") as out:
        for annotation, video_path, pair_info in selected:
            video_id = str(annotation["id"])
            pair_id, canonical_template = pair_info
            caption = annotation.get("label", "")
            answer = caption if answer_mode == "caption" and caption else canonical_template
            sample = {
                "id": f"{split}_{video_id}",
                "video": video_path,
                "pair_id": pair_id,
                "pair_role": "A" if normalize_template(canonical_template) == normalize_template(SYMMETRIC_PAIRS[pair_id][0]) else "B",
                "action_template": canonical_template,
                "conversations": [
                    {
                        "from": "human",
                        "value": "<video>\nWhich action is being performed?",
                    },
                    {"from": "gpt", "value": answer},
                ],
            }
            out.write(json.dumps(sample, ensure_ascii=False) + "\n")
            samples.append(sample)
            counts[pair_id] += 1
            template_counts[canonical_template] += 1

    report = {
        "split": split,
        "input_annotations": len(annotations),
        "written": len(selected),
        "target": sum(template_quotas.values()),
        "sampling_shortages": shortages,
        "missing_video_count": len(missing_videos),
        "missing_video_ids_preview": missing_videos[:20],
        "pair_counts": dict(sorted(counts.items())),
        "template_counts": dict(sorted(template_counts.items())),
        "output": str(output_path),
    }
    return report, samples


def write_jsonl(path: Path, samples: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")


def add_direction_tasks(split: str, base_samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tasks = []
    for base in base_samples:
        answer = DIRECTION_LABELS.get(base["action_template"])
        if answer is None:
            continue
        tasks.append({
            "id": f"{base['id']}_direction",
            "task_type": "direction_judgment",
            "video": base["video"],
            "pair_id": base["pair_id"],
            "action_template": base["action_template"],
            "conversations": [
                {"from": "human", "value": "<video>\n判断视频中主要动作的方向。"},
                {"from": "gpt", "value": answer},
            ],
        })
    return tasks


def reverse_video(source: Path, destination: Path) -> None:
    """Write a real frame-reversed WebM clip; do not just reverse its label."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        return
    temporary = destination.with_suffix(".tmp.webm")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-vf", "reverse", "-an",
        "-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8",
        "-crf", "32", "-b:v", "0", str(temporary),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg created no output for {source}")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def add_temporal_order_tasks(
    split: str,
    base_samples: list[dict[str, Any]],
    output_dir: Path,
    seed: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    count = min(REVERSAL_SAMPLE_COUNTS[split], len(base_samples))
    rng = random.Random(seed)
    chosen = rng.sample(base_samples, count)
    tasks: list[dict[str, Any]] = []
    reversed_videos: list[str] = []
    for base in chosen:
        original_path = Path(base["video"])
        reversed_path = output_dir / "reversed_videos" / split / f"{original_path.stem}_reversed.webm"
        reverse_video(original_path, reversed_path)
        reversed_videos.append(str(reversed_path.resolve()))
        for order, video_path, answer in (
            ("forward", str(original_path), "原始时间顺序"),
            ("reversed", str(reversed_path.resolve()), "倒序（帧序反转）"),
        ):
            tasks.append({
                "id": f"{base['id']}_temporal_{order}",
                "task_type": "frame_order_identification",
                "video": video_path,
                "source_video_id": base["id"],
                "pair_id": base["pair_id"],
                "action_template": base["action_template"],
                "conversations": [
                    {"from": "human", "value": "<video>\n判断该视频是按原始时间顺序播放，还是帧序被反转了？"},
                    {"from": "gpt", "value": answer},
                ],
            })
    rng.shuffle(tasks)
    return tasks, reversed_videos


def add_pair_comparison_tasks(
    split: str,
    base_samples: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_pair_role: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for sample in base_samples:
        by_pair_role.setdefault(sample["pair_id"], {"A": [], "B": []})[sample["pair_role"]].append(sample)

    tasks: list[dict[str, Any]] = []
    per_pair = PAIR_COMPARISON_COUNTS[split]
    for pair_id, templates in SYMMETRIC_PAIRS.items():
        roles = by_pair_role.get(pair_id, {"A": [], "B": []})
        if not roles["A"] or not roles["B"]:
            continue
        rng.shuffle(roles["A"])
        rng.shuffle(roles["B"])
        for index in range(min(per_pair, len(roles["A"]), len(roles["B"]))):
            sample_a, sample_b = roles["A"][index], roles["B"][index]
            tasks.append({
                "id": f"{split}_{pair_id}_compare_{index:03d}",
                "task_type": "symmetric_pair_comparison",
                "videos": [sample_a["video"], sample_b["video"]],
                "pair_id": pair_id,
                "action_templates": list(templates),
                "conversations": [
                    {
                        "from": "human",
                        "value": "视频A：<video>\n视频B：<video>\n分别判断两个视频的动作，并说明它们的方向或结果差异。",
                    },
                    {
                        "from": "gpt",
                        "value": f"视频A：{templates[0]}；视频B：{templates[1]}。两者区别是前者与后者在动作方向或结果上相反。",
                    },
                ],
            })
    rng.shuffle(tasks)
    return tasks


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=default_root,
                        help="SSV2 directory containing labels/ and 20bn-something-something-v2/")
    parser.add_argument("--output-dir", type=Path, default=default_root / "symmetric_instructions_agentic",
                        help="Directory for per-split ShareGPT JSONL and manifest")
    parser.add_argument("--train-size", type=int, default=2000,
                        help="Target number of balanced training instructions")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible sampling")
    parser.add_argument("--answer-mode", choices=("template", "caption"), default="template",
                        help="Use the action class template or the available annotation caption")
    return parser.parse_args()


def allocate_template_quotas(total: int) -> dict[str, int]:
    """Distribute a split total evenly across pairs and their two action classes."""
    pair_total, remainder = divmod(total, len(SYMMETRIC_PAIRS))
    quotas: dict[str, int] = {}
    for index, templates in enumerate(SYMMETRIC_PAIRS.values()):
        count = pair_total + (index < remainder)
        role_a_count = count // 2
        role_b_count = count - role_a_count
        quotas[normalize_template(templates[0])] = role_a_count
        quotas[normalize_template(templates[1])] = role_b_count
    return quotas


def main() -> None:
    args = parse_args()
    if args.train_size < 1:
        raise ValueError("--train-size must be a positive integer")
    labels_dir = args.data_root / "labels"
    video_dir = args.data_root / "20bn-something-something-v2"
    if not labels_dir.is_dir() or not video_dir.is_dir():
        raise FileNotFoundError(
            f"Expected labels/ and 20bn-something-something-v2/ under {args.data_root}"
        )

    template_lookup = make_template_to_pair()
    full_sizes = {
        split: len(load_annotations(labels_dir, split))
        for split in ("train", "validation", "test")
    }
    split_targets = {
        "train": args.train_size,
        "validation": int(args.train_size * full_sizes["validation"] / full_sizes["train"] + 0.5),
        "test": int(args.train_size * full_sizes["test"] / full_sizes["train"] + 0.5),
    }
    reports = []
    for split in ("train", "validation", "test"):
        split_seed = args.seed + (0, 1, 2)[("train", "validation", "test").index(split)]
        base_report, base_samples = export_split(
            split=split,
            labels_dir=labels_dir,
            video_dir=video_dir,
            output_path=args.output_dir / f"{split}.jsonl",
            template_lookup=template_lookup,
            answer_mode=args.answer_mode,
            template_quotas=allocate_template_quotas(split_targets[split]),
            seed=split_seed,
        )
        direction_tasks = add_direction_tasks(split, base_samples)
        temporal_tasks, reversed_videos = add_temporal_order_tasks(
            split, base_samples, args.output_dir, split_seed + 100
        )
        comparison_tasks = add_pair_comparison_tasks(split, base_samples, split_seed + 200)

        task_outputs = {
            "direction_judgment": args.output_dir / f"{split}_direction.jsonl",
            "frame_order_identification": args.output_dir / f"{split}_temporal_order.jsonl",
            "symmetric_pair_comparison": args.output_dir / f"{split}_pair_comparison.jsonl",
        }
        write_jsonl(task_outputs["direction_judgment"], direction_tasks)
        write_jsonl(task_outputs["frame_order_identification"], temporal_tasks)
        write_jsonl(task_outputs["symmetric_pair_comparison"], comparison_tasks)
        reports.append({
            **base_report,
            "additional_tasks": {
                "direction_judgment": {
                    "written": len(direction_tasks),
                    "output": str(task_outputs["direction_judgment"]),
                },
                "frame_order_identification": {
                    "written": len(temporal_tasks),
                    "source_clips_reversed": len(reversed_videos),
                    "reversed_videos_dir": str((args.output_dir / "reversed_videos" / split).resolve()),
                    "output": str(task_outputs["frame_order_identification"]),
                },
                "symmetric_pair_comparison": {
                    "written": len(comparison_tasks),
                    "output": str(task_outputs["symmetric_pair_comparison"]),
                    "multi_video_schema": "videos: [video_a_path, video_b_path]",
                },
            },
        })
    manifest = {
        "dataset": "Something-Something V2",
        "selection": "25 curated direction-inverse or contrasting-outcome action pairs",
        "tasks": [
            "action_recognition",
            "direction_judgment",
            "frame_order_identification",
            "symmetric_pair_comparison",
        ],
        "temporal_reversal": "Reversed clips are physically re-encoded with FFmpeg frame reversal; original clips are kept as paired controls.",
        "note": "Single-video files retain the existing video/conversations schema. Pair-comparison files use a videos array with two paths and require a loader that binds the two <video> markers in order.",
        "answer_mode": args.answer_mode,
        "seed": args.seed,
        "full_split_sizes": full_sizes,
        "sampling": {
            "strategy": "deterministic, pair-balanced stratified sampling",
            "train_target": args.train_size,
            "validation_test_targets_scaled_from_full_split_ratios": True,
            "split_targets": split_targets,
        },
        "symmetric_pairs": {key: list(value) for key, value in SYMMETRIC_PAIRS.items()},
        "splits": reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
