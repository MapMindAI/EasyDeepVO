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

Only coverage-only attention helps on the NPU: its indices are constant, so it stays one fused attention operator.
`export_static_onnx.py --coverage-key-budget 0.5 --coverage-steps 6` exports it. The full operator does not:

| Step | On the RK3588 |
| --- | --- |
| k-means, TopK, gathers in one fixed-shape graph | Converts, but 571 ms per layer (dense: about 80 ms) with wrong outputs |
| Clustered attention alone, equal-sized clusters | 71–121 ms, more than the dense layer: most of it is input transfer, transposes and reshapes |
| k-means and top keys on the CPU | About 10 ms per loop step, plus 5–8 ms to gather keys and values |
| Dynamic cluster sizes | Not possible: RKNN shapes are fixed. Equal-sized clusters keep less of the attention |

`export_sparse_attention.py` and `benchmark_sparse_attention_npu.py` reproduce these, at 7 frames of 256x224 (N = 1687).

## Reproduce

```bash
python vggt_mu/benchmark_global_attention.py --stages budget filter coverage_only coverage_steps candidates
python vggt_mu/benchmark_global_attention.py --stages filter_clusters clusters kmeans weighting warm_start seed \
    --frames 8 32 --sizes 256x256 --output-dir output/vggt_mu_global_attention_ablation
python vggt_mu/benchmark_map_selection.py --strategies nearest_spaced --counts 5 15 \
    --global-attention <config.yaml> --output-dir output/<new folder>
python vggt_mu/analyze_attention_mass.py --size 256x256 --output-dir output/vggt_mu_attention_mass/256x256
```
