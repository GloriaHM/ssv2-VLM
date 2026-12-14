# Qwen3-VL Video Action Fine-Tuning on SSv2

[简体中文](README.md) | **English**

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

## How the data is constructed

All data derives from SSv2 videos and the official template labels. Nothing is manually re-annotated.

**1. Select classes.** `build_symmetric_instructions.py` keeps 25 curated pairs, i.e. **50 SSv2 action-template classes**. These are selected contrast classes, not all SSv2 classes. Videos whose template is outside these pairs are dropped. See the [complete action-template list](docs/training-action-classes.md).

**2. Sample base clips.** For each split, clips are sampled with a fixed seed (`--seed`, default 42). The target size is spread evenly across the groups and, inside each group, across its two opposing templates. Validation and test targets are scaled from the full SSv2 split-size ratios. Each sampled clip becomes an action-recognition record whose answer is the canonical SSv2 template.

**3. Derive extra tasks from the same clips.**

| Task | How it is built |
|---|---|
| Direction judgment | Rule-based mapping from the clip's own template to a direction label (for example `pushing something from left to right` -> `left_to_right`). It reuses the template label; it is not a new annotation. |
| Temporal order | A subset of clips is frame-reversed with FFmpeg and re-encoded as real WebM files. Each source clip gives two records: the original (forward) and the reversed copy. |
| Paired-video comparison | One clip from each side of an opposing pair is combined into one two-video record. The answer names each action and states that they contrast. The per-split counts are small. |

**4. Merge.** `merge_multitask_instructions.py` concatenates the four task files per split, checks for duplicate IDs and shuffles them with a fixed seed.

**5. Convert to training format.** `prepare_ms_swift_data.py --task-specific-v3` rewrites each record into ms-swift format:
- `conversations` become `messages` and the video path becomes a `videos` list.
- Each task gets a task-specific English prompt that fixes the output format.
- Answers become JSON, for example `{"answer":"left_to_right"}`.
- Direction records use one of three prompts by family (object motion, camera motion, spatial relation), each listing its allowed labels. Direction labels are canonicalized English tokens such as `pan_left`, `tilt_up`, `front`.
- Temporal-order answers are `original order` or `reversed order`; pair-comparison answers use `A: <action>; B: <action>; relation: contrast`.

The 25 pairs define the selected action classes; direction judgment, temporal-order identification, and paired-video comparison are additional task types, not extra action classes. The 3,405-record v3 training set therefore means 3,405 examples across tasks, not 3,405 classes.

**Evaluation set.** The 570-record benchmark covers six groups: action recognition (293), camera motion (72), object motion (72), spatial relation (36), reversed-video detection (72) and paired comparison (25). It uses the same record format as the converted training data. It is not included in this repository.

**Released split files.** `data/ssv2_v3_splits/` contains the exact v3 ms-swift files used for training and evaluation: `train.jsonl` (3,405 records), `validation.jsonl` (508) and `test.jsonl` (554), plus `manifest.json`. Each record stores a text prompt, the canonical answer, task metadata, and a `videos` path that points to the SSv2 `.webm` file on the training machine (`/root/autodl-tmp/ssv2/20bn-something-something-v2/<id>.webm`). The files contain no video bytes. To reproduce, place the official SSv2 videos at that path or edit the `videos` field to your local root. The 570-record benchmark is still not included.

**Intentional design choices and limits.**

- Opposing pairs are balanced so a model cannot score well by always guessing one direction.
- Reversed clips are re-encoded videos, not relabeled originals.
- Because direction labels come from the template, a direction answer is checkable but adds no information beyond the template. Treat these tasks as consistency tests rather than independent evidence.
- Some task groups have few records (pair comparison, push/pull difficult cases); report counts with any score.

## Setup

1. Download SSv2 and its annotations from the dataset's official distribution. Do not commit the videos, raw label files, or the 570-record benchmark to this repository. The v3 split files under `data/ssv2_v3_splits/` are the only derived data committed here.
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

### Version comparison (570-record benchmark)

Train FPS is the training-side sampling rate; Eval FPS is the inference-side rate. Subgroup columns show accuracy with the sample count `n`. Push/Pull are hard-case hit counts out of 12 each.

| Version | Trainable parts | Train records | Train FPS | Eval FPS | Prompt | Overall | Action (293) | Camera (72) | Object motion (72) | Spatial (36) | Reverse (72) | Pair compare (25) | Push | Pull |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (Qwen3-VL-8B-Instruct) | zero-shot | 0 | - | 1 | native | 19.47% | 0.00% | 61.11% | 15.28% | 50.00% | 52.78% | 0.00% | 0/12 | 0/12 |
| v3 | frozen ViT/aligner, LLM LoRA | 3,405 | 1 | 1 | native | 60.35% | 51.19% | 80.56% | 66.67% | 77.78% | 61.11% | 64.00% | 8/12 | 0/12 |
| v4 | frozen, +160 opposite pairs | 3,565 | 1 | 1 | native | 60.00% | 50.17% | 80.56% | 66.67% | 77.78% | 65.28% | 56.00% | 9/12 | 1/12 |
| v5 | frozen, +400 pull-only | 3,805 | 1 | 1 | native | 42.11% | 29.35% | 80.56% | 51.39% | 52.78% | 50.00% | 16.00% | 0/12 | 3/12 |
| v6 | unfrozen ViT top-4 + aligner | 3,805 | 2 | 1 | native | 42.81% | 31.40% | 80.56% | 50.00% | 52.78% | 50.00% | 12.00% | 0/12 | 3/12 |
| v7 | unfrozen ViT top-4 + aligner, balanced | 3,685 | 2 | 1 | native | 41.05% | 27.65% | 80.56% | 48.61% | 52.78% | 50.00% | 20.00% | 0/12 | 0/12 |
| v8 | re-frozen, balanced + 80 pair | 3,685 | 1 | 1 | native | 60.18% | 49.83% | 80.56% | 66.67% | 77.78% | 62.50% | 72.00% | 7/12 | 0/12 |
| v9 (v3, 2 FPS train) | re-frozen | 3,405 | 2 | 1 | native | 57.89% | 47.78% | 79.17% | 68.06% | 75.00% | 58.33% | 60.00% | 6/12 | 0/12 |
| v3 + contact prompt (ablation A) | frozen | 3,405 | 1 | 1 | contact | 62.11%* | 53.92% | 80.56% | 66.67% | 77.78% | 62.50% | 68.00% | 4/12 | 8/12 |
| v3 + 4 FPS eval (ablation B) | frozen | 3,405 | 1 | 4 | native | 64.91% | 55.97% | 87.50% | 73.61% | 86.11% | 56.94% | 72.00% | 5/12 | 0/12 |
| v3 + 4 FPS + contact prompt | frozen | 3,405 | 1 | 4 | contact | 65.26%* | 57.00% | 87.50% | 73.61% | 86.11% | 56.94% | 68.00% | 2/12 | 9/12 |
| v8 + 4 FPS + contact prompt | re-frozen | 3,685 | 1 | 4 | contact | 61.58%* | 53.24% | 80.56% | 66.67% | 77.78% | 62.50% | 64.00% | 6/12 | 6/12 |

\* Contact-prompt rows were produced with the oracle-gated `push_pull` scope (see below) and are diagnostics, not deployable scores.

Takeaways:

- Freezing the visual encoder and aligner matters on this small dataset: unfreezing (v6, v7) dropped overall accuracy to about 41-43% and pair comparison to 12-20%; re-freezing (v8) restored 60.18% and 72% on pair comparison.
- Heavily imbalanced extra data (v5) hurt other tasks; a balanced mix (v8) did not.
- Raising only the inference frame rate (1 -> 4 FPS) gave +4.56 points without retraining (60.35% -> 64.91%). SSv2 clips are 240p, 12 fps and about 4 s, so 1 FPS yields only about 4 frames and 4 FPS yields 12-16.
- Raising the training FPS to 2 (v9) did not help.
- Subgroups such as pair comparison (n=25) and push/pull (n=12 each) are small, so differences of a few points are noise.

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
- `data/ssv2_v3_splits/`: v3 train/validation/test JSONL and manifest (text only, no videos).
- `docs/experiment-results.md`: concise result summary and evaluation caveats.
- `docs/training-action-classes.md`: all 25 selected template pairs (50 SSv2 action classes).
