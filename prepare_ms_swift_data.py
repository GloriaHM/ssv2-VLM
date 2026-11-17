#!/usr/bin/env python3
"""Convert the project multitask JSONL files to ms-swift's messages/videos schema."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "symmetric_instructions_multitask"
OUTPUT = ROOT / "qwen_staged_experiments" / "ms_swift"
SPLITS = ("train", "validation", "test")

DIRECTION_ANSWERS = {
    "pushing something from left to right": "left to right",
    "pulling something from left to right": "left to right",
    "pushing something from right to left": "right to left",
    "pulling something from right to left": "right to left",
    "moving something up": "upward",
    "moving something down": "downward",
    "turning the camera left while filming something": "camera turns left",
    "turning the camera right while filming something": "camera turns right",
    "turning the camera upwards while filming something": "camera tilts upward",
    "turning the camera downwards while filming something": "camera tilts downward",
    "moving something towards the camera": "toward the camera",
    "moving something away from the camera": "away from the camera",
    "moving something closer to something": "toward another object",
    "moving something away from something": "away from another object",
    "moving something and something closer to each other": "two objects move closer together",
    "moving something and something away from each other": "two objects move farther apart",
    "dropping something in front of something": "placed in front of another object",
    "putting something in front of something": "placed in front of another object",
    "dropping something behind something": "placed behind another object",
    "putting something behind something": "placed behind another object",
    "holding something in front of something": "held in front of another object",
    "holding something behind something": "held behind another object",
}

UNIFIED_PROMPTS = {
    "action_recognition": (
        "<video>\nTask: identify the action. Return JSON only with one key, answer. "
        "Use the concise canonical English action label; do not add an explanation."
    ),
    "direction_judgment": (
        "<video>\nTask: identify the action direction or spatial relation. Return JSON only "
        "with one key, answer. Use a concise English direction label; do not add an explanation."
    ),
    "frame_order_identification": (
        "<video>\nTask: identify the playback order. Return JSON only with one key, answer. "
        'Use exactly "original order" or "reversed order".'
    ),
    "symmetric_pair_comparison": (
        "Video A: <video>\nVideo B: <video>\nTask: identify each action and their contrast. "
        "Return JSON only with one key, answer. Format the value exactly as "
        '"A: <action label>; B: <action label>; relation: contrast".'
    ),
}

TASK_SPECIFIC_V2_PROMPTS = {
    "action_recognition": (
        "<video>\nWatch the clip and classify the primary human-object action. Choose the most "
        "specific canonical Something-Something action label; focus on the interaction and its "
        "outcome, not merely the object's identity or motion direction. Return only a JSON object "
        'with one string field: {"answer":"<action label>"}. No explanation.'
    ),
    "direction_judgment": (
        "<video>\nTrack the relevant object's movement relative to the image, camera, or another "
        "object. Report only its direction or spatial relation; do not name the broader action "
        "class. Use the canonical direction phrase for this clip. Return only a JSON object with "
        'one string field: {"answer":"<direction or spatial relation>"}. No explanation.'
    ),
    "frame_order_identification": (
        "<video>\nDetermine whether the displayed frames progress in the clip's original forward "
        "time order or have been reversed. Judge temporal progression, not the action category. "
        'Return only a JSON object with one string field: {"answer":"original order"} or '
        '{"answer":"reversed order"}. No explanation.'
    ),
    "symmetric_pair_comparison": (
        "Video A: <video>\nVideo B: <video>\nClassify each clip independently using its most "
        "specific canonical Something-Something action label, then state the contrast between "
        "the two actions. Keep A and B labels in the requested order. Return only a JSON object "
        'with one string field: {"answer":"A: <action label>; B: <action label>; relation: contrast"}. '
        "No explanation outside that value."
    ),
}

DIRECTION_FAMILY_BY_TEMPLATE = {
    "pushing something from left to right": "object_motion",
    "pulling something from left to right": "object_motion",
    "pushing something from right to left": "object_motion",
    "pulling something from right to left": "object_motion",
    "moving something up": "object_motion",
    "moving something down": "object_motion",
    "moving something towards the camera": "object_motion",
    "moving something away from the camera": "object_motion",
    "moving something closer to something": "object_motion",
    "moving something away from something": "object_motion",
    "moving something and something closer to each other": "object_motion",
    "moving something and something away from each other": "object_motion",
    "turning the camera left while filming something": "camera_motion",
    "turning the camera right while filming something": "camera_motion",
    "turning the camera upwards while filming something": "camera_motion",
    "turning the camera downwards while filming something": "camera_motion",
    "dropping something in front of something": "spatial_relation",
    "putting something in front of something": "spatial_relation",
    "holding something in front of something": "spatial_relation",
    "dropping something behind something": "spatial_relation",
    "putting something behind something": "spatial_relation",
    "holding something behind something": "spatial_relation",
}

DIRECTION_V3_LABELS = {
    "pushing something from left to right": "left_to_right",
    "pulling something from left to right": "left_to_right",
    "pushing something from right to left": "right_to_left",
    "pulling something from right to left": "right_to_left",
    "moving something up": "up",
    "moving something down": "down",
    "moving something towards the camera": "toward_camera",
    "moving something away from the camera": "away_from_camera",
    "moving something closer to something": "closer_to_object",
    "moving something away from something": "farther_from_object",
    "moving something and something closer to each other": "objects_closer_together",
    "moving something and something away from each other": "objects_farther_apart",
    "turning the camera left while filming something": "pan_left",
    "turning the camera right while filming something": "pan_right",
    "turning the camera upwards while filming something": "tilt_up",
    "turning the camera downwards while filming something": "tilt_down",
    "dropping something in front of something": "front",
    "putting something in front of something": "front",
    "holding something in front of something": "front",
    "dropping something behind something": "behind",
    "putting something behind something": "behind",
    "holding something behind something": "behind",
}

DIRECTION_FAMILY_PROMPTS = {
    "object_motion": (
        "<video>\nTask: classify the primary object's motion relative to the image, camera, or "
        "other object. Do not classify camera motion or the broader action. Return one label only "
        "inside the JSON answer. Allowed labels: left_to_right, right_to_left, up, down, "
        "toward_camera, away_from_camera, closer_to_object, farther_from_object, "
        "objects_closer_together, objects_farther_apart."
    ),
    "camera_motion": (
        "<video>\nTask: classify camera motion only. Track global scene movement caused by the "
        "camera; do not report object motion. Return one label only inside the JSON answer. "
        "Allowed labels: pan_left, pan_right, tilt_up, tilt_down."
    ),
    "spatial_relation": (
        "<video>\nTask: identify whether the target object is in front of or behind its reference "
        "object. Report spatial order only; do not report the action verb. Return one label only "
        "inside the JSON answer. Allowed labels: front, behind."
    ),
}

TASK_SPECIFIC_V3_PROMPTS = {
    task: prompt for task, prompt in TASK_SPECIFIC_V2_PROMPTS.items()
    if task != "direction_judgment"
}


def unified_answer(row: dict[str, Any], task_specific_v3: bool = False) -> str:
    task = row["task_type"]
    if task == "action_recognition":
        return row["action_template"]
    if task == "direction_judgment":
        if task_specific_v3:
            try:
                return DIRECTION_V3_LABELS[row["action_template"]]
            except KeyError as error:
                raise ValueError(f"No v3 direction label for {row['action_template']!r}") from error
        try:
            return DIRECTION_ANSWERS[row["action_template"]]
        except KeyError as error:
            raise ValueError(f"No English direction label for {row['action_template']!r}") from error
    if task == "frame_order_identification":
        if "messages" in row:
            target = row["messages"][-1]["content"]
        else:
            target = next(message["value"] for message in row["conversations"]
                          if message["from"] == "gpt")
        return "reversed order" if target.startswith("倒序") else "original order"
    if task == "symmetric_pair_comparison":
        first, second = row["action_templates"]
        return f"A: {first}; B: {second}; relation: contrast"
    raise ValueError(f"Unknown task type: {task!r}")


def convert(row: dict[str, Any], unified_format: bool = False,
            task_specific_v2: bool = False, task_specific_v3: bool = False) -> dict[str, Any]:
    videos = row.get("videos")
    if videos is None:
        video = row.get("video")
        if not video:
            raise ValueError(f"Missing video path in {row.get('id')}")
        videos = [video]
    conversations = row.get("conversations")
    if not conversations:
        raise ValueError(f"Missing conversations in {row.get('id')}")

    messages = []
    marker_count = 0
    if unified_format or task_specific_v2 or task_specific_v3:
        task = row["task_type"]
        if task_specific_v3 and task == "direction_judgment":
            try:
                direction_family = DIRECTION_FAMILY_BY_TEMPLATE[row["action_template"]]
            except KeyError as error:
                raise ValueError(f"No v3 direction family for {row['action_template']!r}") from error
            prompt = DIRECTION_FAMILY_PROMPTS[direction_family]
        else:
            prompt_map = (TASK_SPECIFIC_V3_PROMPTS if task_specific_v3 else
                          TASK_SPECIFIC_V2_PROMPTS if task_specific_v2 else UNIFIED_PROMPTS)
            if task not in prompt_map:
                raise ValueError(f"Unknown task type in {row.get('id')}: {task!r}")
            direction_family = None
            prompt = prompt_map[task]
        marker_count = prompt.count("<video>")
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(
                {"answer": unified_answer(row, task_specific_v3)},
                ensure_ascii=False, separators=(",", ":"))},
        ]
    else:
        for message in conversations:
            role = {"human": "user", "gpt": "assistant"}.get(message["from"], message["from"])
            content = message["value"]
            marker_count += content.count("<video>")
            messages.append({"role": role, "content": content})
    if marker_count != len(videos):
        raise ValueError(
            f"{row.get('id')}: {marker_count} video markers but {len(videos)} paths"
        )
    if not all(Path(path).is_file() for path in videos):
        raise FileNotFoundError(f"A video file is missing in {row.get('id')}")

    converted = {
        "id": row["id"],
        "task_type": row["task_type"],
        "messages": messages,
        "videos": videos,
        "images": [],
        "audios": [],
    }
    for key in ("pair_id", "pair_role", "action_template", "action_templates", "source_video_id"):
        if key in row:
            converted[key] = row[key]
    if task_specific_v3 and row["task_type"] == "direction_judgment":
        converted["direction_family"] = direction_family
    return converted


def inspect_swift_dataset(path: Path) -> dict[str, Any]:
    """Load and preprocess a JSONL file with the installed ms-swift dataset loader."""
    from swift.dataset import load_dataset

    train, val = load_dataset([str(path)], split_dataset_ratio=0, shuffle=False, strict=True)
    sample = train[0]
    return {"records": len(train), "messages": sample.get("messages"),
            "videos": sample.get("videos"), "keys": sorted(sample)}


def write_rows(source: Path, target: Path, limit: int | None = None,
               unified_format: bool = False, task_specific_v2: bool = False,
               task_specific_v3: bool = False) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with source.open(encoding="utf-8") as inp, target.open("w", encoding="utf-8") as out:
        for line in inp:
            if not line.strip():
                continue
            if limit is not None and count >= limit:
                break
            out.write(json.dumps(convert(json.loads(line), unified_format, task_specific_v2,
                                          task_specific_v3),
                                  ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    reports = {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unified-format", action="store_true",
                        help="Use English prompts and a common JSON answer envelope")
    parser.add_argument("--task-specific-v2", action="store_true",
                        help="Use task-specific English prompts and the common JSON answer envelope")
    parser.add_argument("--task-specific-v3", action="store_true",
                        help="Use direction-family prompts and labels in a separate v3 output directory")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    selected_styles = sum((args.unified_format, args.task_specific_v2, args.task_specific_v3))
    if selected_styles > 1:
        parser.error("Choose only one unified-format mode")
    output_name = ("ms_swift_task_specific_v3" if args.task_specific_v3 else
                   "ms_swift_task_specific_v2" if args.task_specific_v2 else
                   "ms_swift_unified" if args.unified_format else "ms_swift")
    default_output = OUTPUT.parent / output_name
    output_dir = args.output_dir or default_output
    for split in SPLITS:
        reports[split] = write_rows(SOURCE / f"{split}.jsonl", output_dir / f"{split}.jsonl",
                                    unified_format=args.unified_format,
                                    task_specific_v2=args.task_specific_v2,
                                    task_specific_v3=args.task_specific_v3)
    swift_load_checks = {}
    if not (args.unified_format or args.task_specific_v2 or args.task_specific_v3):
        for experiment in ("smoke_100", "medium_500"):
            for split in ("train", "validation"):
                path = ROOT / "qwen_staged_experiments" / experiment / f"{split}.jsonl"
                converted_path = output_dir / experiment / f"{split}.jsonl"
                reports[f"{experiment}_{split}"] = write_rows(path, converted_path)
                swift_load_checks[f"{experiment}_{split}"] = inspect_swift_dataset(converted_path)
    else:
        for split in ("train", "validation"):
            swift_load_checks[split] = inspect_swift_dataset(output_dir / f"{split}.jsonl")
    manifest = {
        "format": "ms-swift messages + videos JSONL",
        "video_binding": "videos array follows the order of <video> markers in messages content",
        "outputs": reports,
        "ms_swift_loader_checks": {key: {k: v for k, v in value.items() if k != "messages"}
                       for key, value in swift_load_checks.items()},
        "source": str(SOURCE),
        "unified_format": args.unified_format or args.task_specific_v2 or args.task_specific_v3,
        "prompt_version": "task_specific_v3" if args.task_specific_v3 else
                  "task_specific_v2" if args.task_specific_v2 else
                  "unified_v1" if args.unified_format else "legacy",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
