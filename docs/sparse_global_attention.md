# Sparse global attention

`vggt_mu/sparse_global_attention.py` replaces the attention operator of VGGT-μ's global block with a training-free
sparse one, after [ASAP-3R](https://arxiv.org/abs/2612.14391) ([code](https://github.com/ry-lu/asap3r)). Weights,
encoder, frame attention and heads are unchanged, and dense attention stays the default. Results:
[wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-Sparse-Global-Attention).

## What it replaces

VGGT-μ's trunk loops one frame block and one global block 12 times. The global block attends over all N = frames x
(17 + H·W / 256) tokens: 6 heads of 64, LayerNorm on q and k, no RoPE. Each frame has 17 special tokens (1 camera, 16
registers). The module docstring describes the sparse operator.

## Use

```python
install_global_attention(model, GlobalAttentionConfig.from_yaml(Path("vggt_mu/global_attention.yaml")))
```

| Field | Default | Meaning |
| --- | --- | --- |
| `mode` | `dense` | `dense`, `sparse`, or `hybrid` (dense up to `dense_token_threshold` tokens) |
| `key_budget` | 0.25 | Patch keys per query, as a fraction of all N tokens |
| `top_key_ratio` | 0.5 | Share of the budget spent on top keys; 0 is coverage-only: no clustering, constant indices |
| `num_clusters`, `kmeans_iterations` | 32, 2 | k-means on the queries of all heads together |
| `coverage_weighting` | true | Add log(beta) to the coverage keys' scores |
| `filter_missed_top_keys` | false | Leave coverage keys that would have been top keys out of the weighting |
| `centroid_warm_start` | false | Start k-means from the previous loop step's centroids, with half the iterations |
| `dense_token_threshold` | 0 | For `hybrid` |
| `sparse_steps` | null | Only the first loop steps are sparse |
| `seed` | 0 | k-means' starting queries |

It runs one scene per batch, and `VGGTMu.query` (the map cache) stays dense. The ONNX of `export_onnx.py` is dense.

Recommended settings (VO accuracy within the noise of dense; 32 frames at 256x256 on the GPU):

| Where | Settings | Speedup |
| --- | --- | --- |
| GPU, about 32 frames | `key_budget` 0.15, `num_clusters` 64, `filter_missed_top_keys`, `centroid_warm_start` | 1.21x |
| RK3588, localization at 7 images | `key_budget` 0.5, `top_key_ratio` 0, `sparse_steps` 6 | 1.15x, encoder excluded |
| Under 16 frames on the GPU | `dense` | |

## Where the attention mass is

`analyze_attention_mass.py` measures ASAP-3R's Observation 1 on VGGT-μ: the share of each query's dense softmax weight
that a key set holds. At 25%, each query's own top keys hold 85–88% of it (the paper: 73–98%), our selection 79–80% and
a fixed 2x2 grid 30%. Heads 0, 1 and 3 are concentrated (top 25%: 98–100%), head 2 puts half its weight on the first
frame, and heads 4 and 5 are diffuse (62–75%): the sparse attention loses most there. The top keys hold more in later
loop steps and slightly more with more frames.

## Decisions

- **Budget.** It counts patch keys only. The special tokens are always kept, with their own weight, on top of it, as in
  the official code: at 256x256 they add 6% of N.
- **Full budget.** Coverage and top keys then hold every key, so the output equals the dense one (tested).
- **No N x N matrix.** Top keys come from a clusters x keys product, per head and loop step.
- **Coverage keys.** The R2 low-discrepancy sequence, the same patches in every frame, other patches at each loop step.
- **Batching.** Clusters run in batches of 8 of similar size, padded to the largest one of the batch.

## Differences from ASAP-3R

- 32 clusters by default, not 128: VGGT-μ's windows have far fewer tokens than the paper's scenes.
- k-means runs on all queries; the official code samples them.
- beta is the paper's Eq. 3. The official code refines it twice: a per-query filter of missed top keys, and a correction
  for the number of effective samples. `filter_missed_top_keys` is the first one per cluster instead of per query; the
  second is left out. With both patched out of the official code, the clusters, top keys, beta and outputs match
  (`test_matches_official`).
- Attention runs in PyTorch's `scaled_dot_product_attention`, not in a custom kernel.
- Not in the paper: `sparse_steps`, and warm-started centroids across loop steps, after
  [LoopMap](https://github.com/facebookresearch/loopmap).

## RK3588

Coverage-only attention has constant indices, so it stays one fused attention operator:
`export_static_onnx.py --coverage-key-budget 0.5 --coverage-steps 6` exports it.

The full operator runs split, per loop step: the NPU projects q, k and v; numpy normalizes them, runs k-means, picks
each cluster's top keys and applies the filter. The attention then runs either in numpy on the CPU, cluster by
cluster, or on the NPU. The NPU needs fixed shapes, so each cluster's queries are cut into groups of ceil(N / G),
2 G groups in all, each carrying its cluster's keys; moving those copies makes it the slower of the two. On real
frames the layer is 0.2–2.5% off PyTorch's with the attention on the CPU, 3.5–7% on the NPU (norm of the difference;
the NPU's dense layer: 3.3–5.4%).

One global attention layer, 6 images (5 map images and the query), 10% budget with the filter, attention on the CPU
(numpy on the four Cortex-A76 cores), against the dense layer on the NPU (ms):

| Image (W×H), tokens | Dense | 8 clusters | 16 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 224×256, 1446 | 56 | 73 | 79 | 105 | 134 | 161 |
| 288×320, 2262 | 142 | 126 | 136 | 156 | 198 | 293 |
| 352×384, 3270 | 282 | 219 | 222 | 249 | 305 | 442 |
| 448×512, 5478 | 936 | 440 | 425 | 474 | 594 | 781 |

With the attention on the NPU: 112–1222 ms at 224×256, 508–3380 at 448×512. At 224×256 the steps around the
attention (q, k, v projection 21 ms, norms 7, output projection 6) already cost most of the dense layer. Global
attention is 69% of the localization model's time at 224×256 and 87% at 448×512 (encoder excluded), so a faster layer
carries through almost fully. But the settings that are faster lose most of the localization accuracy (8 clusters:
5–6% within 0.25 m / 2°, dense 45–61%), so dense at 224×256 stays best:
[wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-Sparse-Attention-on-RK3588).

Dead ends:

| Tried | On the RK3588 |
| --- | --- |
| k-means, TopK and gathers in one fixed-shape graph | 571 ms per layer at 7 frames of 256×224 (dense: about 80 ms), wrong outputs |
| Gathering keys and values on the NPU (Gather on row ids) | Correct, but slower: the attention with the gather alone takes 1,058 ms at 448×512 and 64 clusters, the whole layer with a numpy gather 1,048 |
| One key set per loop step for all queries (top candidates for any cluster, plus coverage keys), one plain attention on the NPU | At 224×256 the layer only ties dense (56.5 vs 56.4 ms at 318 keys) and localization falls to 4–45% (dense 60.8%) |
| q and k LayerNorm at the end of a graph, or slices of one joint q, k, v projection | The NPU hangs until its 6 s timeout |
| Dynamic cluster sizes | Not possible: RKNN shapes are fixed |

```bash
python vggt_rk3588/export_sparse_attention.py --frames 6 --width 448 --height 512 --key-budget 0.1 --num-clusters 16 \
    --parts dense qkv attend --sequence data/vggt_mu_front_640x544/<sequence> --output-dir output/vggt_rk3588/sparse_attention
python vggt_rk3588/convert_rknn.py output/vggt_rk3588/sparse_attention/<model>.onnx  # each model
OPENBLAS_NUM_THREADS=4 taskset -c 4-7 python vggt_rk3588/benchmark_sparse_attention_npu.py <dir>/dense_*_fp16.rknn \
    <dir>/attend_*_fp16.rknn  # on the board
```

## Reproduce

```bash
python vggt_mu/benchmark_global_attention.py --stages budget filter coverage_only coverage_steps candidates
python vggt_mu/benchmark_global_attention.py --stages filter_clusters clusters kmeans weighting warm_start seed \
    --frames 8 32 --sizes 256x256 --output-dir output/vggt_mu_global_attention_ablation
python vggt_mu/benchmark_map_selection.py --strategies nearest_spaced --counts 5 15 \
    --global-attention <config.yaml> --output-dir output/<new folder>
python vggt_mu/analyze_attention_mass.py --size 256x256 --output-dir output/vggt_mu_attention_mass/256x256
```
