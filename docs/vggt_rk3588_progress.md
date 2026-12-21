# VGGT-μ on the RK3588 NPU: progress log

Results: [wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-RK3588). Usage: [vggt_rk3588/README.md](../vggt_rk3588/README.md).


VO model: N=5, 144x256, fp16, rknn-toolkit2 2.4.2a1. Times are the median of 10 runs of `rknnlite` inference (input
conversion included).

| Date | Step | Result |
| --- | --- | --- |
| 2026-12-10 | First conversion | Runs: 1112 ms per window (3 cores). Outputs wrong |
| 2026-12-10 | Simulator per-layer analysis | DINOv3's residual stream reaches 8.5e4, past the fp16 maximum: inf, then NaN from encoder block 3. Fixed by scaling the encoder residual stream by 1/8 (exact in fp32). The simulator then matches onnxruntime (cosine 1.00000 on every output) |
| 2026-12-10 | Board runtime 2.3.2 -> 2.5.0 (matching rknn-toolkit-lite2) | No change in accuracy; removes the version-mismatch warning |
| 2026-12-10 | Inputs | Model takes only `images` as (N, 3, H, W), normalization folded into the patch embedding. `rknnlite` permutes a 4-D NCHW input in place, so repeated calls on one array cycled through three wrong inputs; `benchmark_npu.py` passes a copy per call |
| 2026-12-10 | Board timing | 1115 ms (cores 0_1_2), 1169 ms (0_1), 1174 ms (0): extra cores barely help |
| 2026-12-10 | Board accuracy | Still wrong: solved poses differ from onnxruntime's by 87 to 96% of the translation, focal 255 vs 188 px, scale 1.54 vs 1.67. Same with stacked batch-1 input, optimization levels 0 and 1, and 1- and 2-frame models. Probe outputs: patch embedding and block 0 norm1 exact, block 0 attention output wrong (cosine 0.12), though right in the simulator |
| 2026-12-10 | Block 0 attention scores | Encoder block 0's attention scores reach 7e5 (every other layer stays under 8.2e3): past fp16 on the hardware, which the simulator computes more precisely. Fixed by computing block 0's scores divided by 64, subtracting the row maximum, then multiplying back (exact in fp32; in fp16 emulation the pose moves 0.1 mm) |
| 2026-12-10 | Board accuracy, fixed | Outputs within 0.4 to 2.9% of each output's largest absolute value. Poses vs onnxruntime: 2 to 5 cm over 3.36 m of travel, at most 0.03 deg; focal within 1 px, scale 1.664 vs 1.670 |
| 2026-12-10 | Board timing | 1190 ms (cores 0_1_2), 1237 ms (0_1), 1232 ms (0): extra cores barely help |
| 2026-12-10 | Profile (`RKNN_LOG_LEVEL=4`) | Two thirds of op time is single-core (attention, LayerNorm, reshapes); layout ops (Reshape, Split, RoPE slicing) cost about as much as the matmuls. Encoder about 45% |
| 2026-12-10 | `enable_flash_attention` | No change (1201 ms) |
| 2026-12-10 | Full int8 (w8a8, 24 real windows to calibrate) | 905 ms, outputs wrong (DINOv3's outlier activations) |
| 2026-12-10 | Exact graph rewrites (`export_static_onnx.py` docstring): patch embedding as two 4x4 convolutions on the stacked frames, encoder RoPE in the channel layout, frame-block qk-norm and RoPE in the per-head channel layout | 1190 -> about 920 ms. Encoder RoPE alone saves 240 ms |
| 2026-12-10 | NPU and CPU governors `performance` | Original 1025 ms, rewritten 807 ms (20 runs, spread under 10%). With the default governors, times vary by 10 to 15% between sessions |
| 2026-12-10 | Accuracy over 24 held-out windows (4 sequences), vs onnxruntime fp32 | Original: scale error median 0.70% (max 4.6%), max translation error per window median 1.35% of travel (max 3.6%). Rewritten: 0.95% (3.5%), 1.36% (3.2%): same within fp16 noise. One window is not enough to compare: on the reference window the rewritten model's scale was off by 2.4% |
| 2026-12-10 | Hybrid int8, `auto_hybrid` (layers below cosine 0.98 kept fp16) | 820 ms, outputs wrong (scale off 4x) |
| 2026-12-14 | Hybrid int8, only the 80 MLP matmuls int8 (`hybrid_quantization_step1/2`) | 776 vs 821 ms fp16 (-5%), but scale error median 29%: int8 is not worth it here |
| 2026-12-14 | Split into the per-frame encoder and the rest (`--part`), governors `performance` | Encoder, one frame: 72 ms on cores 0_1_2, 92 ms on core 0; 5 frames batched 350 ms; 3 single-core contexts in parallel: 5 frames in 206 ms, 15 in 573 ms (38 ms per frame). Rest: 444 ms on cores 0_1_2, 500 ms on core 0, 631 ms on core 0 while encoders run on cores 1 and 2 (56 ms per frame there). Full model 788 ms in the same session. Accuracy over the 24 held-out windows: scale error median 1.13% (max 3.6%), translation error median 1.28% of travel (max 3.1%), same as the full model |
| 2026-12-14 | Localization at 256x224, known poses and focal lengths (`--part conditioned-rest`, the input of the trunk summed on the host), N = 5–8 | Per query with the map tokens buffered: 946, 1140, 1440, 1711 ms. Over the benchmark's 4268 queries with 5–8 images, recall within 1 point of onnxruntime's |
| 2026-12-14 | Localization with vggt-mu's ReferenceCache (`--part cache` / `query`, R = N − 1 map frames, 256x224) | With the cache reused, a query costs 410, 457, 509, 562 ms (R = 4–7) vs 946–1711 ms for the full model. A cache rebuilt per query costs more than the full model (1056–2222 ms): the cache model moves 35–62 MiB of keys and values. Passing the cache in fp16 saves 50–110 ms per query. Accuracy over the 4268 N = 5–8 queries (PyTorch fp32): recall at 0.25 m / 2° 49.8% → 36.1% (`query()` as upstream) or 41.8% with the query's focal length; the NPU matches PyTorch (120 queries, error difference median 1.3 cm) |
| 2026-12-14 | Loop steps 8, 10, 12, 14, 16 (`--steps`; trained with 8 to 16), 256x224 localization | Full model per query (R = 4–7 map frames): 648–1173 ms at 8 steps, 904–1698 at 12, 1193–2273 at 16; map cache reused: 314–412, 420–551, 505–699 ms. Recall at 0.25 m / 2° (N = 5–8, PyTorch fp32): full model 46.1 / 49.8 / 51.6%, query with its focal length 38.1 / 41.8 / 42.6% at 8 / 12 / 16 steps |
| 2026-12-17 | Sparse global attention (rknn-toolkit2 2.5.0, N = 7 at 256x224) | Clustered attention (ASAP-3R) is slower than the dense layer (71–121 vs about 80 ms) and wrong when k-means and TopK are in the graph. Coverage-only attention (constant indices): 31, 40, 56 ms per layer at a 10, 25, 50% budget |
| 2026-12-18 | Coverage-only attention in the first loop steps only (`--coverage-key-budget`, `--coverage-steps`) | Conditioned rest, N = 7 at 256x224: dense 1205 ms; 50% in 6 steps 1050, 25% in 3 steps 1088, 50% in all 12 steps 934 ms. Rest, N = 5 at 144x256: 399, 387, 381, 346 ms. In all 12 steps it is too inaccurate |
| 2026-12-18 | Full sparse global attention split between NPU and numpy (`export_sparse_attention.py`, 10% budget, filter), N = 6 at 224x256 to 448x512, 8–128 clusters | Per layer: dense 56, 142, 282, 936 ms; best sparse (8 clusters) 112, 157, 234, 527 ms. More clusters are slower: each group carries its cluster's keys. A q/k LayerNorm at the end of a graph hangs the NPU; Gather on the NPU is slower. Localization accuracy (PyTorch): settings faster than dense lose 6–49 points; dense at 224x256 stays best |
| 2026-12-20 | Sparse attention in numpy on the CPU (A76 cores), only the q, k, v projection on the NPU; and one key set shared by all queries | Per layer at 8 / 32 clusters: 73 / 105 ms at 224x256 (dense 56), 440 / 474 ms at 448x512 (dense 936): faster than the NPU attention everywhere, but not than dense at 224x256. The shared key set only ties dense at 224x256 and localization falls to 4–45% |

Dead ends: clustered sparse attention below 352x384, or with more than 32 clusters ([sparse_global_attention.md](sparse_global_attention.md#rk3588)); computing block 0's row maximum with MaxPool on the NPU instead of ReduceMax on the CPU is slower.

Next:
- VO streaming in an application: buffer each frame's tokens so a window pays only the rest (444 ms) plus its new frames, or run the rest on core 0 and the encoder on cores 1 and 2 (631 ms per window). The rest is mostly global attention over 805 tokens (`exSDPAttention`, single core: 13 ms x 12 loop steps).
- Try lower resolution or fewer frames, and the C API.
- Localization with a reusable map cache: keep the cache on the NPU between queries with the C API's
  `rknn_set_io_mem` instead of passing 35–62 MiB per call; recover the accuracy lost because the map frames don't
  attend to the query.
- Localization: global attention over N x 241 tokens dominates (677 of 1440 ms at N = 7); fewer or smaller map images cut it quadratically.
