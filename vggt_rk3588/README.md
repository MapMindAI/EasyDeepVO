# vggt_rk3588

VGGT-μ on the RK3588 NPU (Firefly ROC-RK3588S-PC, 3 NPU cores, librknnrt 2.5.0). Work in progress.

| File | Runs on | What it does |
| --- | --- | --- |
| `export_static_onnx.py` | host, vggt-mu env | VGGT-μ -> ONNX at one fixed (N, H, W), with no control flow |
| `convert_rknn.py` | host, rknn-toolkit2 | Static ONNX -> fp16 RKNN for rk3588 |
| `make_reference.py` | host, vggt-mu env | One window of real frames and the onnxruntime outputs of `vggt_mu/models/vggtmu.onnx`, as an npz |
| `benchmark_npu.py` | board, rknn-toolkit-lite2 | NPU inference time, and the NPU outputs vs the reference |
| `benchmark_split_npu.py` | board, rknn-toolkit-lite2 | The same for the split models: encoder per frame (sequential, one context per core), rest, and both at once |
| `compare_poses.py` | host, vggt-mu env | Solved poses, focal lengths and scale from the NPU outputs vs the reference |

The fastest setup splits the model in two, for N = 5 at 144x256 (results on the wiki,
[VGGT-μ on the RK3588 NPU](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-RK3588)):
- `vggtmu_encoder_n1_144x256_fp16.rknn`: one frame (1, 3, 144, 256) in [0, 1] -> its tokens (1, 144, 384); 68 ms.
- `vggtmu_rest_n5_144x256_fp16.rknn`: the 5 frames' tokens concatenated, (1, 720, 384) -> the network outputs; 444 ms.

The repo holds no RKNN models; build them with the commands below (the Docker image has both environments).
Each frame's tokens can be computed once as it arrives and reused by every window that contains it.

RKNN needs static shapes, so each (N, H, W) is its own model. The RKNN model takes only `images`, the N frames stacked
along the height as (1, 3, N*H, W) in [0, 1], with no conditioning (VO); `export_static_onnx.py`'s docstring says why.

```bash
export PYTHONPATH=$PWD/vggt-mu/src
python vggt_rk3588/export_static_onnx.py --frames 5 --width 256 --height 144  # -> output/vggt_rk3588/vggtmu_n5_144x256.onnx
python vggt_rk3588/make_reference.py --frames 5 --width 256 --height 144     # -> output/vggt_rk3588/reference_n5_144x256.npz
python vggt_rk3588/convert_rknn.py output/vggt_rk3588/vggtmu_n5_144x256.onnx   # -> ..._fp16.rknn (rknn-toolkit2 env, about 6 min)
```

The split models, from the same script (each export is checked against the unmodified model in
onnxruntime; the one-frame encoder needs two converter rules off, or the converter crashes):

```bash
python vggt_rk3588/export_static_onnx.py --part encoder --frames 1   # -> output/vggt_rk3588/vggtmu_encoder_n1_144x256.onnx
python vggt_rk3588/export_static_onnx.py --part rest --frames 5      # -> output/vggt_rk3588/vggtmu_rest_n5_144x256.onnx
python vggt_rk3588/convert_rknn.py output/vggt_rk3588/vggtmu_encoder_n1_144x256.onnx \
    --disable-rules bypass_two_transpose swap_transpose_concat
python vggt_rk3588/convert_rknn.py output/vggt_rk3588/vggtmu_rest_n5_144x256.onnx
```

For localization (known poses and focal lengths, the query last), `--part conditioned-rest --frames N` exports the rest
on one input `x`: the special tokens, the encoder tokens and the pose embedding added on the host (`trunk_input`).

With Docker (`artifacts/Dockerfile`, see `docs/development.md` for the `easydeepvo` alias): `python` exports,
`/opt/rknn/bin/python` converts with rknn-toolkit2 2.5.0, the board runtime's version (the wiki's timings came from
2.4.2a1):

```bash
easydeepvo python vggt_rk3588/export_static_onnx.py --part rest --frames 5
easydeepvo /opt/rknn/bin/python vggt_rk3588/convert_rknn.py output/vggt_rk3588/vggtmu_rest_n5_144x256.onnx
```

On the board (librknnrt 2.5.0 in `/usr/lib`; 2.3.2 backed up in `~/EasyDeepVO/runtime/`), with the repo's
`common/` and `vggt_rk3588/` copied to `~/EasyDeepVO` and rknn-toolkit-lite2 2.5.0 and ruamel.yaml installed in
`~/EasyDeepVO/pylib` (`pip3 install --target`; the board has no venv):

```bash
cd ~/EasyDeepVO && PYTHONPATH=pylib python3 vggt_rk3588/benchmark_npu.py \
    output/vggt_rk3588/vggtmu_n5_144x256_fp16.rknn output/vggt_rk3588/reference_n5_144x256.npz --cores 0_1_2 \
    --save-outputs output/vggt_rk3588/npu_outputs_n5_144x256.npz
PYTHONPATH=pylib python3 vggt_rk3588/benchmark_split_npu.py output/vggt_rk3588/vggtmu_encoder_n1_144x256_fp16.rknn \
    output/vggt_rk3588/vggtmu_rest_n5_144x256_fp16.rknn output/vggt_rk3588/reference_n5_144x256.npz \
    --save-outputs output/vggt_rk3588/npu_outputs_split.npz
```

For stable and lowest times, pin the NPU and CPU clocks first (until reboot; DDR is already at `performance`):

```bash
sudo sh -c 'echo performance > /sys/class/devfreq/fdab0000.npu/governor
  for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done'
```

Per-op NPU times: run `benchmark_npu.py` with `RKNN_LOG_LEVEL=4 ... --warmup 1 --runs 1` (profiling inflates the times).

Back on the host, after copying the npz back:

```bash
python vggt_rk3588/compare_poses.py output/vggt_rk3588/reference_n5_144x256.npz output/vggt_rk3588/npu_outputs_n5_144x256.npz
```

## Progress

Model: N=5, 144x256, fp16, rknn-toolkit2 2.4.2a1. Times are the median of 10 runs of `rknnlite` inference (input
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

Dead ends: computing block 0's row maximum with MaxPool on the NPU instead of ReduceMax on the CPU is slower.

Next:
- Streaming with the split models: buffer each frame's tokens so a window pays only the rest (444 ms) plus its new frames (72 ms each), or run the rest on core 0 and the encoder on cores 1 and 2 (631 ms per window, encoding keeps up). The rest is mostly global attention over 805 tokens (`exSDPAttention`, single core: 13 ms x 12 loop steps).
- Try lower resolution or fewer frames, and the C API.
- Conditioning (known poses, for localization) is fixed to none: with conditioning inputs the board gave wrong outputs.
