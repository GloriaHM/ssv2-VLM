#!/usr/bin/env python3
"""Evaluate Qwen-VL checkpoints on direct-video and sampled-frame inputs."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from build_symmetric_instructions import SYMMETRIC_PAIRS
from prepare_ms_swift_data import DIRECTION_FAMILY_BY_TEMPLATE, DIRECTION_V3_LABELS

ROOT = Path(__file__).resolve().parent
ACTION_CANDIDATES = tuple(sorted({label for pair in SYMMETRIC_PAIRS.values() for label in pair}))
DIRECTION_CANDIDATES = {
    family: tuple(sorted({DIRECTION_V3_LABELS[template]
                          for template, mapped_family in DIRECTION_FAMILY_BY_TEMPLATE.items()
                          if mapped_family == family}))
    for family in {"object_motion", "camera_motion", "spatial_relation"}
}


def load_runner():
    spec = importlib.util.spec_from_file_location("qwen_sft_runner", ROOT / "run_ms_swift_sft.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bind_video_reader(reader):
    from qwen_vl_utils import vision_process
    vision_process.VIDEO_READER_BACKENDS["decord"] = reader
    vision_process.VIDEO_READER_BACKENDS["torchvision"] = reader
    vision_process.FORCE_QWENVL_VIDEO_READER = "decord"
    vision_process.FPS = 1.0
    vision_process.FPS_MAX_FRAMES = 8
    vision_process.VIDEO_MAX_TOKEN_NUM = 256
    vision_process.IMAGE_MAX_TOKEN_NUM = 256
    vision_process.MODEL_SEQ_LEN = 4096
    vision_process.get_video_reader_backend.cache_clear()


def make_messages(sample: dict[str, Any], mode: str, frames_by_path: dict[str, list[Image.Image]] | None = None):
    paths = sample.get("videos") or [sample["video"]]
    path_index = 0
    messages = []
    source_messages = sample["messages"]
    if source_messages and source_messages[-1].get("role") == "assistant":
        source_messages = source_messages[:-1]
    for message in source_messages:
        content = []
        chunks = re.split(r"(<video>)", message["content"])
        for chunk in chunks:
            if chunk == "<video>":
                if path_index >= len(paths):
                    raise ValueError(f"{sample['id']}: more video markers than paths")
                path = paths[path_index]
                path_index += 1
                if mode == "video":
                    content.append({"type": "video", "video": path})
                else:
                    if frames_by_path is None:
                        raise ValueError("frames_by_path is required in frame mode")
                    content.extend({"type": "image", "image": frame} for frame in frames_by_path[path])
            elif chunk:
                content.append({"type": "text", "text": chunk})
        messages.append({"role": message["role"], "content": content})
    if path_index != len(paths):
        raise ValueError(f"{sample['id']}: {len(paths)} paths but {path_index} video markers")
    return messages


def uniform_prompt(sample: dict[str, Any]) -> str:
    task = sample["task_type"]
    if task == "action_recognition":
        return (
            "<video>\nClassify the primary human-object action. Choose exactly one label from "
            f"this candidate set: {json.dumps(ACTION_CANDIDATES, ensure_ascii=False)}. "
            'Return only JSON matching this schema: {"answer":"<one candidate label>"}. '
            "Do not explain."
        )
    if task == "direction_judgment":
        family = sample["direction_family"]
        candidates = DIRECTION_CANDIDATES[family]
        family_instruction = {
            "object_motion": "Classify the primary object's motion relative to the image, camera, or another object.",
            "camera_motion": "Classify camera motion only, not object motion.",
            "spatial_relation": "Classify the target object's spatial order relative to its reference object.",
        }[family]
        return (
            f"<video>\n{family_instruction} Choose exactly one label from "
            f"this candidate set: {json.dumps(candidates, ensure_ascii=False)}. "
            'Return only JSON matching this schema: {"answer":"<one candidate label>"}. '
            "Do not explain."
        )
    if task == "frame_order_identification":
        return (
            "<video>\nDetermine whether playback is in the original forward order or reversed. "
            'Choose exactly one of "original order" or "reversed order". '
            'Return only JSON matching this schema: {"answer":"<one candidate label>"}. '
            "Do not explain."
        )
    if task == "symmetric_pair_comparison":
        return (
            "Video A: <video>\nVideo B: <video>\nClassify each action independently. "
            f"For each video choose one action label from: {json.dumps(ACTION_CANDIDATES, ensure_ascii=False)}. "
            'Set relation to exactly "same" or "contrast". Return only JSON matching this schema: '
            '{"answer":"A: <candidate label>; B: <candidate label>; relation: <same|contrast>"}. '
            "Do not explain."
        )
    raise ValueError(f"Unsupported task type for uniform answer space: {task!r}")


def make_uniform_messages(sample: dict[str, Any], mode: str,
                          frames_by_path: dict[str, list[Image.Image]] | None = None):
    uniform_sample = dict(sample)
    uniform_sample["messages"] = [{"role": "user", "content": uniform_prompt(sample)}]
    return make_messages(uniform_sample, mode, frames_by_path)


def expected_in_output(sample: dict[str, Any], prediction: str) -> bool:
    expected_text = sample["messages"][-1]["content"]
    try:
        expected_payload = json.loads(expected_text)
    except json.JSONDecodeError:
        expected_payload = None
    if isinstance(expected_payload, dict) and isinstance(expected_payload.get("answer"), str):
        try:
            predicted_payload = json.loads(prediction)
        except json.JSONDecodeError:
            predicted_answer = prediction.strip().strip('"')
        else:
            if not isinstance(predicted_payload, dict) or not isinstance(predicted_payload.get("answer"), str):
                return False
            predicted_answer = predicted_payload["answer"]
        normalized = re.sub(r"\s+", "", predicted_answer.lower())
        target = re.sub(r"\s+", "", expected_payload["answer"].lower())
        return target == normalized

    normalized = re.sub(r"\s+", "", prediction.lower())
    if sample["task_type"] == "symmetric_pair_comparison":
        return all(re.sub(r"\s+", "", label.lower()) in normalized
                   for label in sample["action_templates"])
    target = re.sub(r"\s+", "", expected_text.lower())
    if target in normalized:
        return True
    if sample["task_type"] == "direction_judgment":
        action_template = re.sub(r"\s+", "", sample.get("action_template", "").lower())
        return bool(action_template and action_template in normalized)
    return False


def metric_group(sample: dict[str, Any]) -> str:
    if sample["task_type"] == "direction_judgment" and sample.get("direction_family"):
        return f"direction_judgment/{sample['direction_family']}"
    return sample["task_type"]


def predict(model, processor, sample, mode, frames_by_path=None, qwen3=False,
            uniform_answer_space=False) -> tuple[str, float]:
    from qwen_vl_utils import process_vision_info
    messages = (make_uniform_messages(sample, mode, frames_by_path) if uniform_answer_space
                else make_messages(sample, mode, frames_by_path))
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if qwen3:
        images, videos, video_kwargs = process_vision_info(
            messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        if videos:
            videos, video_metadata = zip(*videos)
            videos, video_metadata = list(videos), list(video_metadata)
        else:
            video_metadata = None
        inputs = processor(text=[prompt], images=images, videos=videos,
                           video_metadata=video_metadata, padding=True, return_tensors="pt",
                           do_resize=False, **video_kwargs)
    else:
        images, videos = process_vision_info(messages)
        inputs = processor(text=[prompt], images=images, videos=videos, padding=True,
                           return_tensors="pt")
    device = model.get_input_embeddings().weight.device
    inputs = inputs.to(device)
    start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    elapsed = time.perf_counter() - start
    generated = output_ids[:, inputs.input_ids.shape[1]:]
    answer = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    return answer, elapsed


def select_samples(rows: list[dict[str, Any]], seed: int, all_validation: bool = False) -> list[dict[str, Any]]:
    if all_validation:
        return list(rows)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for task, count in (("action_recognition", 5), ("direction_judgment", 5),
                        ("symmetric_pair_comparison", 5)):
        candidates = [row for row in rows if row["task_type"] == task]
        rng.shuffle(candidates)
        selected.extend(candidates[:count])

    temporal = [row for row in rows if row["task_type"] == "frame_order_identification"]
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for row in temporal:
        pairs.setdefault(row["source_video_id"], {})[row["id"].rsplit("_", 1)[-1]] = row
    complete_pairs = [pair for pair in pairs.values() if set(pair) == {"forward", "reversed"}]
    rng.shuffle(complete_pairs)
    for pair in complete_pairs[:2]:
        selected.extend((pair["forward"], pair["reversed"]))
    rng.shuffle(selected)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        default=Path(os.environ.get("QWEN_VL_MODEL", str(ROOT / "models/Qwen3-VL-8B-Instruct"))))
    parser.add_argument("--adapter", type=Path,
                        default=ROOT / "outputs/qwen3vl_8b_direction_family_v3_qlora/checkpoint-600")
    parser.add_argument("--baseline", action="store_true",
                        help="Evaluate the un-finetuned base model without loading the LoRA adapter")
    parser.add_argument("--data", type=Path,
                        default=ROOT / "qwen_staged_experiments/ms_swift_task_specific_v3/validation.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/video_vs_frames.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--all-validation", action="store_true",
                        help="Evaluate every validation record instead of the quick stratified subset")
    parser.add_argument("--mode", choices=("video", "frames", "both"), default="both",
                        help="Input mode; use video for a base-vs-fine-tuned test-set comparison")
    parser.add_argument("--fps", type=float, default=1.0,
                        help="Sampling rate used by the video reader")
    parser.add_argument("--max-frames", type=int, default=8,
                        help="Maximum number of frames sampled per video")
    parser.add_argument("--video-pixel-limit", type=int, default=200704,
                        help="Maximum pixel count passed to the video/image processor")
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="Load the base with NF4/double quantization, matching the formal QLoRA setup")
    parser.add_argument("--require-complete", action="store_true",
                        help="Fail if any selected sample could not be generated")
    parser.add_argument("--uniform-answer-space", action="store_true",
                        help="Use identical task-specific candidate labels, prompt constraints, and JSON schema for base and adapter")
    args = parser.parse_args()

    os.environ["FPS"] = str(args.fps)
    os.environ["FPS_MAX_FRAMES"] = str(args.max_frames)
    os.environ["VIDEO_MAX_PIXELS"] = str(args.video_pixel_limit)
    reader = load_runner().read_video
    bind_video_reader(reader)
    from qwen_vl_utils import vision_process
    from transformers import AutoConfig, AutoProcessor
    vision_process.FPS = args.fps
    vision_process.FPS_MAX_FRAMES = args.max_frames
    vision_process.VIDEO_MAX_PIXELS = args.video_pixel_limit

    model_config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    qwen3 = any("Qwen3VL" in architecture for architecture in model_config.architectures or [])
    if qwen3:
        from transformers import Qwen3VLForConditionalGeneration
        model_class = Qwen3VLForConditionalGeneration
    else:
        from transformers import Qwen2VLForConditionalGeneration
        model_class = Qwen2VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    if hasattr(processor.image_processor, "max_pixels"):
        processor.image_processor.max_pixels = args.video_pixel_limit
    if hasattr(processor.image_processor, "size") and isinstance(processor.image_processor.size, dict):
        processor.image_processor.size["longest_edge"] = args.video_pixel_limit
    model_kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto",
                    "attn_implementation": "sdpa", "local_files_only": True}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    model = model_class.from_pretrained(args.model, **model_kwargs)
    if not args.baseline:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False, local_files_only=True)
    model.eval()

    rows = [json.loads(line) for line in args.data.open(encoding="utf-8") if line.strip()]
    selected = select_samples(rows, args.seed, args.all_validation)
    results = []
    total = len(selected)
    evaluation_modes = ("video", "frames") if args.mode == "both" else (args.mode,)
    for index, sample in enumerate(selected, start=1):
        paths = sample.get("videos") or [sample["video"]]
        frames_by_path = {}
        if args.mode in ("frames", "both"):
            for path in paths:
                video, _, _ = reader({"video": path, "fps": args.fps, "max_frames": args.max_frames})
                frames_by_path[path] = [Image.fromarray(frame.permute(1, 2, 0).cpu().numpy()) for frame in video]
        item = {"id": sample["id"], "task_type": sample["task_type"],
            "metric_group": metric_group(sample),
            "direction_family": sample.get("direction_family"),
            "expected": sample["messages"][-1]["content"], "pair_id": sample.get("pair_id")}
        for mode in evaluation_modes:
            try:
                prediction, elapsed = predict(model, processor, sample, mode, frames_by_path, qwen3,
                                              args.uniform_answer_space)
                item[mode] = {"prediction": prediction, "correct": expected_in_output(sample, prediction),
                              "seconds": round(elapsed, 3)}
            except Exception as error:
                item[mode] = {"error": f"{type(error).__name__}: {error}"}
        results.append(item)
        status = " ".join(f"{mode}={item[mode].get('correct')}" for mode in evaluation_modes)
        print(f"[{index}/{total}] {sample['task_type']} {status}", flush=True)

    errors = sum("correct" not in item.get(mode, {}) for item in results for mode in evaluation_modes)
    if args.require_complete and errors:
        raise RuntimeError(f"Generation evaluation had {errors} failed predictions")

    summary: dict[str, Any] = {}
    for group in sorted({item["metric_group"] for item in results}):
        subset = [item for item in results if item["metric_group"] == group]
        summary[group] = {mode: {
            "n": sum("correct" in item[mode] for item in subset),
            "accuracy": (sum(item[mode].get("correct", False) for item in subset) /
                         max(sum("correct" in item[mode] for item in subset), 1)),
            "mean_seconds": (sum(item[mode].get("seconds", 0) for item in subset) /
                             max(sum("seconds" in item[mode] for item in subset), 1)),
        } for mode in evaluation_modes}
    overall = {}
    for mode in evaluation_modes:
        valid = sum("correct" in item.get(mode, {}) for item in results)
        task_accuracies = [task_summary[mode]["accuracy"] for task_summary in summary.values()
                           if task_summary[mode]["n"]]
        overall[mode] = {
            "n": valid,
            "total": total,
            "accuracy": (sum(item.get(mode, {}).get("correct", False) for item in results) /
                         max(valid, 1)),
            "macro_task_accuracy": sum(task_accuracies) / max(len(task_accuracies), 1),
            "task_count": len(task_accuracies),
        }
    payload = {"model": str(args.model),
               "adapter": None if args.baseline else str(args.adapter),
               "evaluation_mode": "base_model_baseline" if args.baseline else "finetuned_adapter",
               "uniform_answer_space": args.uniform_answer_space,
               "sample_count": total,
               "metric_grouping": "direction_judgment is split by direction_family when present; other tasks use task_type",
               "overall": overall,
               "frame_sampling": {"fps": args.fps, "max_frames": args.max_frames,
                                  "same_sampled_frames_for_both_modes": True,
                                  "image_pixel_limit": args.video_pixel_limit,
                                  "video_pixel_limit": args.video_pixel_limit},
               "summary": summary, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
