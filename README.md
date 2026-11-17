# Qwen3-VL Video Action Fine-Tuning on SSv2

An applied video-understanding project using Qwen3-VL-8B-Instruct and QLoRA to study fine-grained action recognition, motion direction, temporal order, and paired-video comparison on Something-Something V2 (SSv2).

## What this project covers

- Builds multi-task instruction examples from SSv2 action annotations.
- Derives direction answers by mapping selected action templates to canonical direction labels. These are transformed labels, not new annotations.
- Converts ShareGPT-style `conversations` records to ms-swift `messages`/`videos` records.
- Fine-tunes Qwen3-VL-8B-Instruct with 4-bit NF4 QLoRA.
- Evaluates local base and adapter checkpoints on video or consistently sampled frames.
- Compares frame-sampling settings and reports task-level results.

The training run used a 3,405-record multi-task training set. The v3 setup used rank-16 LoRA, alpha 32, dropout 0.05, BF16 compute, and froze the visual encoder and aligner. The committed config is a path-cleaned example, not a self-contained training dataset or checkpoint.

## Data pipeline

```text
SSv2 annotations and videos (downloaded separately)
  -> build_symmetric_instructions.py
  -> merge_multitask_instructions.py
  -> prepare_ms_swift_data.py --task-specific-v3
  -> run_ms_swift_sft.py configs/qwen3vl_8b_qlora_v3.example.json
  -> compare_video_vs_frames.py
```

The intermediate task dataset and the final training dataset are different:

- The intermediate ShareGPT-style records use `conversations`, `from`/`value`, and a `video` path.
- The final ms-swift records use `messages`, `role`/`content`, and a `videos` list. The v3 conversion also changes prompts and canonicalizes target labels.

## Setup

1. Download SSv2 and its annotations from the dataset's official distribution. Do not commit the videos, labels, or derived benchmark records to this repository.
2. Use Python 3.10 or newer and install a compatible environment for PyTorch, Transformers, ms-swift, PEFT, bitsandbytes, qwen-vl-utils, and a supported video decoder (Decord or PyAV). Training and video preprocessing versions must be compatible with the selected Qwen3-VL checkpoint.
3. Edit the paths in `configs/qwen3vl_8b_qlora_v3.example.json` for your model, generated JSONL files, and output directory.

## Build training data

Run from the repository root. Replace `/path/to/SSv2` with the local directory containing `labels/` and `20bn-something-something-v2/`.

```bash
python build_symmetric_instructions.py \
  --data-root /path/to/SSv2 \
  --output-dir ./symmetric_instructions_agentic \
  --train-size 2000

python merge_multitask_instructions.py \
  --source-dir ./symmetric_instructions_agentic \
  --output-dir ./symmetric_instructions_multitask

python prepare_ms_swift_data.py \
  --task-specific-v3 \
  --output-dir ./qwen_staged_experiments/ms_swift_task_specific_v3
```

Generated datasets are local-only and ignored by Git.
The `--train-size` value is the action-recognition sample target; direction, temporal-order, and pair-comparison tasks are added afterward. In the recorded v3 setup this produced 3,405 merged training records.

## Train

After editing the example config:

```bash
python run_ms_swift_sft.py configs/qwen3vl_8b_qlora_v3.example.json
```

## Evaluate a local model or adapter

Use the held-out JSONL in the same schema as the converted training data. The 570-record project benchmark is not included; provide its local path with `--data`.

```bash
python compare_video_vs_frames.py \
  --model /path/to/Qwen3-VL-8B-Instruct \
  --adapter /path/to/checkpoint-600 \
  --data /path/to/570_benchmark.jsonl \
  --output ./outputs/qwen3vl_v3_4fps.json \
  --mode video \
  --all-validation \
  --uniform-answer-space \
  --fps 4 \
  --max-frames 16 \
  --require-complete
```

For the base model, add `--baseline`. Keep model version, prompt, sampled frames, and decoding settings fixed when comparing results.

## Reported results and caveats

On the project's 570-record benchmark, the report recorded 60.35% for the v3 adapter at 1 FPS and 64.91% at 4 FPS without the contact prompt. These are project-specific results, not a claim of general video-understanding ability.

The historical 65.26% contact-prompt result is **not a deployable result**: the corresponding `push_pull` prompt scope uses the gold assistant answer to decide which prompt to inject. Treat it as an oracle-conditioned diagnostic only; rerun with a deployable prompt policy before claiming a production score.

The benchmark and its labels are intentionally excluded. Verify that evaluation videos do not overlap with training videos, and check SSv2 and model license terms before using or redistributing any data or weights.

## Repository contents

- `build_symmetric_instructions.py`: creates action, direction, temporal-order, and pair-comparison tasks.
- `merge_multitask_instructions.py`: merges task files and checks duplicate IDs.
- `prepare_ms_swift_data.py`: converts instruction records to ms-swift format.
- `prepare_staged_experiments.py`: creates stratified smoke/medium subsets.
- `run_ms_swift_sft.py`: starts ms-swift training and registers the WebM reader.
- `compare_video_vs_frames.py`: evaluates a local base model or adapter.
- `configs/`: path-cleaned training example.
- `docs/experiment-results.md`: concise result summary and evaluation caveats.
