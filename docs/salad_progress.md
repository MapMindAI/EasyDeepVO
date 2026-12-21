# SALAD on the VGGT-μ encoder: progress log

Usage: [salad/README.md](../salad/README.md).

## Status (2026-12-21)

Code complete, **not trained**. No optimizer step has run; Recall@k of a trained head is unknown.

| Date | Step | Result |
| --- | --- | --- |
| 2026-12-21 | Datasets on `/mnt/ml-experiment-data/retrieval/` | MSLS (`train_val`, 24 cities; cph val lists) and Pittsburgh are there; GSV-Cities is not. MSLS-val and Pitts30k serve as external validation; Pittsburgh needs symlinks to SALAD's `000/...`, `queries_real/...` names |
| 2026-12-21 | Shared encoder | DINOv3 tokens before `encoder_proj` match `VGGTMu.encode` bit-exactly with the released weights at 256x224, 224x224, 144x256 |
| 2026-12-21 | SALAD head | Matches a clone of serizba/salad (GPL, not vendored) for the small / medium / large presets and Sinkhorn. Trainable parameters: 1.26M (medium, 2112-d), 1.25M (small, 1088-d), 1.41M (large, 8448-d); VGGT-μ's 120.8M frozen |
| 2026-12-21 | Training step on a synthetic GSV-Cities set (no optimizer update) | Forward/backward in fp32, fp16, bf16: head gradients finite, encoder gradients none, encoder stays in eval mode; 0.65 GiB peak on a GTX 1650 |
| 2026-12-21 | Feature cache | Extraction resumes per shard with identical bytes; split from the cache equals the split from images. 183 GB for GSV-Cities at 256x224 |
| 2026-12-21 | Map frame selection | The 9 existing strategies pick the same frames as `master` (810 calls); 3-query benchmark identical to `master` with and without `--salad-checkpoint`; SALAD head 3.2 ms per image |
| 2026-12-21 | Tests | 53 passed in `salad/tests`, 7 in `common/tests` |

## Next steps

1. Get GSV-Cities onto the cloud machine; `python -m salad.inspect_dataset --verify-images` (the CSV and file naming
   were checked against the official code, not the real download).
2. Train medium on an A100 (`python -m salad.train --config salad/configs/medium.yaml`); throughput is unmeasured,
   data loading is the likely bottleneck (16+ workers, local disk).
3. Evaluate E0–E5 on the internal split, MSLS-val and Pitts30k (`python -m salad.evaluate`).
4. Run `benchmark_map_selection.py` with `--salad-checkpoint` against `retrieval` / `retrieval_near`; results to the wiki.
