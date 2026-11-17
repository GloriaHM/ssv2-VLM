# Experiment summary

These are project-specific measurements on a 570-record SSv2-derived benchmark. The benchmark records and model outputs are not included in this repository.

| Setup | Training data | Eval sampling | Contact prompt | Overall accuracy |
|---|---:|---:|---|---:|
| Qwen3-VL-8B-Instruct (base) | none | 1 FPS | no | 19.47% |
| v3 QLoRA | 3,405 records | 1 FPS | no | 60.35% |
| v3 QLoRA | 3,405 records | 4 FPS | no | 64.91% |
| v8 frozen/balanced | 3,685 records | 1 FPS | no | 60.18% |

The v8 1-FPS run reached 72% on the 25-record paired-video comparison subset. Small subgroup counts make these estimates noisy; report the sample count alongside every subgroup score.

## Contact-prompt result warning

The original evaluation script's default `push_pull` scope reads the gold assistant answer to decide whether to inject the contact prompt. Scores from that mode are oracle-conditioned and must not be presented as ordinary inference performance. The reported 65.26% result belongs to this diagnostic setting. A deployable comparison requires a prompt policy that does not inspect labels and a fresh evaluation run.

## Interpretation limits

- The benchmark is small and derived from SSv2; it does not establish broad video reasoning capability.
- The direction task is generated from selected action-template mappings, not independently annotated.
- Comparisons are meaningful only when model, adapter, prompt, video/frame input protocol, frame sampling, and scoring are reported together.
- Public model pretraining contamination cannot be ruled out for this dataset.
