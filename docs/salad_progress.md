# SALAD on the VGGT-μ encoder: progress log

Usage: [salad/README.md](../salad/README.md).

## Status (2026-12-22)

First cloud run done on Pittsburgh + MSLS (no GSV-Cities): SALAD beats the frozen-encoder baselines, but stays far
below published SALAD (about 92 R@1 on Pitts30k). Training places were rebuilt (`prepare_retrieval.py`); retraining
on them is next.

| Date | Step | Result |
| --- | --- | --- |
| 2026-12-21 | Datasets on `/mnt/ml-experiment-data/retrieval/` | MSLS (`train_val`, 24 cities; cph val lists) and Pittsburgh are there; GSV-Cities is not. MSLS-val and Pitts30k serve as external validation; Pittsburgh needs symlinks to SALAD's `000/...`, `queries_real/...` names |
| 2026-12-21 | Shared encoder | DINOv3 tokens before `encoder_proj` match `VGGTMu.encode` bit-exactly with the released weights at 256x224, 224x224, 144x256 |
| 2026-12-21 | SALAD head | Matches a clone of serizba/salad (GPL, not vendored) for the small / medium / large presets and Sinkhorn. Trainable parameters: 1.26M (medium, 2112-d), 1.25M (small, 1088-d), 1.41M (large, 8448-d); VGGT-μ's 120.8M frozen |
| 2026-12-21 | Training step on a synthetic GSV-Cities set (no optimizer update) | Forward/backward in fp32, fp16, bf16: head gradients finite, encoder gradients none, encoder stays in eval mode; 0.65 GiB peak on a GTX 1650 |
| 2026-12-21 | Feature cache | Extraction resumes per shard with identical bytes; split from the cache equals the split from images. 183 GB for GSV-Cities at 256x224 |
| 2026-12-21 | Map frame selection | The 9 existing strategies pick the same frames as `master` (810 calls); 3-query benchmark identical to `master` with and without `--salad-checkpoint`; SALAD head 3.2 ms per image |
| 2026-12-21 | Tests | 53 passed in `salad/tests`, 7 in `common/tests` |
| 2026-12-22 | First training run (A100, medium, 24 epochs, 9 min, 1.1 GiB): 3,330 places / 113k images, Pittsburgh 250k train in 20 m cells with all 24 views of a panorama per place, 8 MSLS cities in 60 m cells without heading | R@1 (best baseline E0–E2 → SALAD): internal 74.0 → 92.0, Pitts30k-test 58.2 → 61.8, MSLS 4 cities (10 m positives, not standard) 10.7 → 17.9. Likely limits: places mixing opposite viewing directions, little data, the portrait 256x224 crop of landscape images. No Pittsburgh leakage (nearest training image 77 m from any test image). VLP R@1 about 8.5% for every method with R@5 about 99%: probably ground truth missing near-duplicates, unverified |
| 2026-12-22 | Places manifest (`places.json`) and new `prepare_retrieval.py` | Pittsburgh: 25 m cell x yaw (14,484 places, 87k images; sampled places show one scene). MSLS: 25 m cell x 45-degree heading, database + query, all 21 train_val cities but cph and sf (107k places, 1.12M images; boston places span 22 m median). Combined: 121,547 places, 1.2M images, 2010 batches per epoch; a feature cache would take about 415 GB. MSLS-val: the official cph + sf lists (18,871 database, 738 of 740 queries), positives within 25 m and 45 degrees |
| 2026-12-22 | `prepare_colmap.py`: places from COLMAP scenes (3DGS captures) by co-visibility | Images reader matches pycolmap on a 2,040-image rig model. Camera centers and viewing directions match pycolmap too. Members must be 2 median camera steps apart or 30 degrees apart in viewing direction: without that, places were runs of near-identical consecutive frames. Two local 360 cube-map scenes without the up/down faces: 32 places, 385 of 1,772 images (median 11 per place); sampled places show one spot from varied viewpoints. Thresholds (10% shared points for a place, 5% buffer) chosen on these two scenes only |
| 2026-12-22 | Cloud COLMAP manifest; duplicate scenes | 111 scenes, 2,068 places, 31,262 images ([wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/SALAD---VGGT-mu-Place-Recognition)). Some captures were processed several times (`dbot_…062742Z`, `_multi`, `_wrong_stereo_extrinsic`), and name-ordered batching puts the copies in one batch as false negatives. `prepare_colmap.py` now drops a scene when 20% of its place images are byte-identical to a larger kept scene, and takes `--exclude-scenes`; the cloud rerun is pending |
| 2026-12-22 | `salad/model/` and `salad/dataset/` subpackages; simplify pass | Dataset CLIs run as `python -m salad.dataset.<name>`; the places manifest writer moved next to its reader in `dataset/places.py`; `MetricLoss` takes its four scalars, so `model/` no longer imports the training config. 65 tests pass |
| 2026-12-22 | Localization benchmark of the four runs; benchmark scenes held out | Without a prior, SALAD (Pittsburgh + MSLS run) raises covered-query recall <0.25 m from 39.2% (class token) to 54.2%; with a 1 m / 15° prior all methods are within 1.5 points. The COLMAP runs trained on the benchmark's map and query sessions; `filter_places.py` drops those 7 sessions and 7 more of the same garden and office (14 cities) |
| 2026-12-23 | Run 5: COLMAP + Pittsburgh + MSLS without the 14 benchmark cities | R@1 Pitts30k-test 84.04, MSLS-val 79.81; localization without a prior 56.5 / 58.9 / 62.7% (covered queries, <0.25 / 0.5 / 1 m), 2.3 points over the Pittsburgh + MSLS run and within a point of the leaked runs. Benchmark pairs and held-out sessions: [localization_benchmark_dataset.md](localization_benchmark_dataset.md) |
| 2026-12-23 | Run 5 head to ONNX (`salad/models/salad_medium_head.onnx`, 4.8 MiB); `evaluate.py --onnx` | Max difference to PyTorch fp32 about 1e-7; on 200 Pitts30k-test queries (5,763 database images) the ONNX head and the checkpoint both give R@1/5/10 84.0 / 93.0 / 95.5. An image-to-descriptor ONNX with the encoder (332 MiB) was dropped as too large for the repo |
| 2026-12-24 | Run 6: run 5 with 20 epochs; its head replaces run 5's in `salad/models/salad_medium_head.onnx` | R@1 Pitts30k-test 86.80, MSLS-val 86.72 (flat from about epoch 16); localization without a prior 56.7 / 61.5 / 65.1% (covered queries), 20.2 / 29.8 / 37.6% on uncovered ones (run 5: 16.3 / 20.8 / 24.2%). ONNX and checkpoint both 87.5 / 93.5 / 96.0 on the 200-query Pitts30k-test subset |

## Next steps

1. Retrain medium from images (not the feature cache: about 415 GB) on `combined/places.json`, default 4 epochs and
   `internal_val_places` 1000, with the commands in `salad/README.md`; choose the checkpoint on internal validation,
   not on the test sets.
2. Evaluate on Pitts30k-test and MSLS-val (also with SALAD's own `msls_val` ground truth, for comparison with
   published numbers); compare the baselines at a landscape size (e.g. 224x288) to measure the crop's cost.
3. Run `prepare_colmap.py` on the cloud 3DGS datasets; check a contact sheet of sampled places and the place count
   per scene before training on them.
4. Check VLP's top-1 matches against its ground truth.
5. GSV-Cities, if it becomes available: `python -m salad.dataset.inspect_dataset --verify-images` first (the CSV and file
   naming were checked against the official code only).
6. Run `benchmark_map_selection.py` with `--salad-checkpoint` against `retrieval` / `retrieval_near`; results to the wiki.
