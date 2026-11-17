#!/usr/bin/env python3
"""Launch ms-swift SFT with a robust local WebM reader for Qwen-VL."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch


def read_video(ele: dict[str, Any]):
    """Use single-threaded Decord and fall back to PyAV for problematic WebM clips."""
    import decord
    from qwen_vl_utils import vision_process as vp

    video_path = ele["video"]
    try:
        reader = decord.VideoReader(video_path, ctx=decord.cpu(0), num_threads=1)
        total_frames = len(reader)
        fps = float(reader.get_avg_fps())
        start_frame, end_frame, total_frames = vp.calculate_video_frame_range(ele, total_frames, fps)
        nframes = vp.smart_nframes(ele, total_frames=total_frames, video_fps=fps)
        indices = torch.linspace(start_frame, end_frame, nframes).round().long().tolist()
        frames = reader.get_batch(indices).asnumpy()
    except Exception:
        import av

        container = av.open(video_path)
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.base_rate or 0)
        decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
        container.close()
        if not decoded or fps <= 0:
            raise ValueError(f"Could not decode video or determine FPS: {video_path}")
        total_frame_count = len(decoded)
        start_frame, end_frame, total_frames = vp.calculate_video_frame_range(ele, total_frame_count, fps)
        nframes = vp.smart_nframes(ele, total_frames=total_frames, video_fps=fps)
        indices = torch.linspace(start_frame, end_frame, nframes).round().long().tolist()
        frames = np.stack([decoded[index] for index in indices])

    video = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
    sample_fps = len(indices) / max(total_frames, 1e-6) * fps
    metadata = {
        "fps": fps,
        "frames_indices": indices,
        "total_num_frames": total_frames,
        "video_backend": "decord-single-thread-or-pyav",
    }
    return video, metadata, sample_fps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    for key, value in config.pop("ENV", {}).items():
        os.environ.setdefault(key, str(value))

    from qwen_vl_utils import vision_process
    vision_process.VIDEO_READER_BACKENDS["decord"] = read_video
    vision_process.VIDEO_READER_BACKENDS["torchvision"] = read_video
    vision_process._read_video_decord = read_video
    vision_process._read_video_torchvision = read_video
    os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"

    from swift.arguments import SftArguments
    from swift.pipelines import sft_main
    from swift.utils.utils import parse_args_from_dict

    sft_main(parse_args_from_dict(SftArguments, config))


if __name__ == "__main__":
    main()
