# vggt_rk3588

VGGT-μ on the RK3588 NPU (Firefly ROC-RK3588S-PC, 3 NPU cores, librknnrt 2.5.0), in fp16. Results:
[VGGT-μ on the RK3588 NPU](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-RK3588). Step-by-step log,
dead ends and next steps: [docs/vggt_rk3588_progress.md](../docs/vggt_rk3588_progress.md).

## Models

RKNN needs static shapes, so each (N, H, W) is its own model. The fastest setup splits VGGT-μ in two: a per-frame
encoder, whose tokens are computed once per frame and reused by every window that contains it, and the rest.

| Model | Input | Output | Time (cores 0_1_2) |
| --- | --- | --- | --- |
| `vggtmu_encoder_n1_<H>x<W>_fp16.rknn` | one frame (1, 3, H, W) in [0, 1] | its tokens (1, P, 384), P = H·W / 256 | 68 ms at 144x256 |
| `vggtmu_rest_n<N>_<H>x<W>_fp16.rknn` (VO) | the N frames' tokens, concatenated (1, N·P, 384) | the network outputs | 444 ms, N = 5 at 144x256 |
| `vggtmu_conditioned_rest_n<N>_<H>x<W>_fp16.rknn` (localization) | `x` (1, N·(17 + P), 384): special tokens + tokens + pose embedding, summed on the host (`trunk_input` in `export_static_onnx.py`) | the network outputs | 1275 ms, N = 7 at 256x224 |
| `vggtmu_cache_n<R>_<H>x<W>_fp16.rknn` (localization, reusable map) | `x` of the R map frames, as the conditioned rest's | keys and values of every loop step and camera-head block, camera features | 614 ms, R = 4 at 256x224 |
| `vggtmu_query_n<R>_<H>x<W>_fp16.rknn` (localization, reusable map) | one frame's `x` (1, 17 + P, 384) and the cache model's outputs | its edges to the R map frames | 298 ms, R = 4 at 256x224 |
| `vggtmu_n<N>_<H>x<W>_fp16.rknn` (one model) | the N frames stacked along the height (1, 3, N·H, W) in [0, 1] | the network outputs | 807 ms, N = 5 at 144x256 |

Known poses and focal lengths reach the network only through the conditioned rest's `x`; `export_static_onnx.py`'s
docstring says why. Every export is checked against the unmodified model in onnxruntime and fails if it differs.

## Quick start: VO with the split models

**1. Build the models (host, Docker only).** The repo holds no RKNN models. `build_rknn.sh` exports and converts the
encoder and the rest with the Docker image (`artifacts/Dockerfile`) into `output/vggt_rk3588/`, in about 10 minutes;
the VGGT-μ weights download once to `~/.cache/torch`.

```bash
vggt_rk3588/build_rknn.sh                                                     # encoder n1 + rest n5, 144x256
vggt_rk3588/build_rknn.sh --frames 7 --height 256 --width 224 --conditioned  # encoder n1 + conditioned rest n7, 256x224
```

It runs `ghcr.io/mapmindai/easydeepvo:latest` (pushed from master; `--image` for another tag or a local build). The
image converts with rknn-toolkit2 2.5.0, the board runtime's version; the wiki's timings came from 2.4.2a1.

**2. Make a reference window (host).** Real frames and the onnxruntime outputs of `vggt_mu/models/vggtmu.onnx`, to
check the NPU against (`--image-dir` for other frames):

```bash
docker run --rm -u $(id -u):$(id -g) -v $PWD:/work ghcr.io/mapmindai/easydeepvo \
    python vggt_rk3588/make_reference.py --frames 5 --height 144 --width 256  # -> output/vggt_rk3588/reference_n5_144x256.npz
```

**3. Set up the board (once).** librknnrt 2.5.0 in `/usr/lib`, and rknn-toolkit-lite2 2.5.0 and ruamel.yaml in
`~/EasyDeepVO/pylib` (the board has no venv):

```bash
pip3 install --target ~/EasyDeepVO/pylib rknn-toolkit-lite2==2.5.0 ruamel.yaml
```

**4. Run on the board.** Copy the code, the models and the reference, pin the clocks (until reboot; without it, times
are 10–15% slower and vary), then time the models and save their outputs:

```bash
# host
rsync -a common vggt_rk3588 firefly@<board>:EasyDeepVO/
rsync -a output/vggt_rk3588/{vggtmu_encoder_n1_144x256_fp16.rknn,vggtmu_rest_n5_144x256_fp16.rknn,reference_n5_144x256.npz} \
    firefly@<board>:EasyDeepVO/output/vggt_rk3588/
# board
sudo sh -c 'echo performance > /sys/class/devfreq/fdab0000.npu/governor
  for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done'
cd ~/EasyDeepVO && PYTHONPATH=pylib python3 vggt_rk3588/benchmark_split_npu.py \
    output/vggt_rk3588/vggtmu_encoder_n1_144x256_fp16.rknn output/vggt_rk3588/vggtmu_rest_n5_144x256_fp16.rknn \
    output/vggt_rk3588/reference_n5_144x256.npz --save-outputs output/vggt_rk3588/npu_outputs_split.npz
```

It times the encoder per frame (one after another, and one context per core), the rest, and the rest on core 0 while
the encoder runs on cores 1 and 2.

**5. Compare the poses (host).** Copy the outputs back, then solve poses, focal lengths and scale from both:

```bash
rsync firefly@<board>:EasyDeepVO/output/vggt_rk3588/npu_outputs_split.npz output/vggt_rk3588/
docker run --rm -u $(id -u):$(id -g) -v $PWD:/work ghcr.io/mapmindai/easydeepvo \
    python vggt_rk3588/compare_poses.py output/vggt_rk3588/reference_n5_144x256.npz output/vggt_rk3588/npu_outputs_split.npz
```

## Localization with a reusable map cache

vggt-mu's `VGGTMu.query` runs the map frames once into a `ReferenceCache`; each query frame then attends to it, while
the map frames never attend to the query. `--part cache` and `--part query` export that split, with `--frames` the
number of map frames R (the module docstring has the tensors):

```bash
python vggt_rk3588/export_static_onnx.py --part cache --frames 4 --height 256 --width 224
python vggt_rk3588/export_static_onnx.py --part query --frames 4 --height 256 --width 224
python vggt_rk3588/convert_rknn.py output/vggt_rk3588/vggtmu_cache_n4_256x224.onnx  # and the query model
# board, with the one-frame encoder at 256x224:
PYTHONPATH=pylib python3 vggt_rk3588/benchmark_query_npu.py <encoder.rknn> <cache.rknn> <query.rknn> --map-frames 4 \
    --rest <conditioned_rest_n5.rknn>
```

With the cache reused, a query costs the encoder plus the query model: 410–560 ms for R = 4–7, against 946–1711 ms for
the full model. It is less accurate: recall at 0.25 m / 2° drops from 49.8% to 41.8% on the localization benchmark,
with the query's focal length added to its input (`localization_query_accuracy.py`, PyTorch fp32, on the host). A
cache rebuilt for every query costs more than the full model, so the split only pays off for a fixed set of map frames.

`--steps` sets the trunk's loop steps (default 12, trained with 8 to 16) in `export_static_onnx.py` and
`localization_query_accuracy.py`; the default output name then ends in `_s<steps>`. `make_reference.py` uses the
12-step ONNX, so `compare_poses.py` holds only at the default.

## Sparse global attention

`--coverage-key-budget 0.5 --coverage-steps 6` (full, rest and conditioned-rest parts) lets the first 6 loop steps
attend to the special tokens and an even half of the patches instead of to all tokens; the name then ends in
`_coverage50x6`. The outputs are approximate. The localization rest at N = 7, 256x224 takes 1050 instead of 1205 ms;
the VO rest at N = 5, 144x256 gains 3–5%, within the noise.

The full sparse attention (clusters, top keys, filter) runs as one layer split between the NPU and numpy:
`export_sparse_attention.py` exports its NPU parts (`dense`, `qkv`, `attend`) with a PyTorch reference, and
`benchmark_sparse_attention_npu.py` times the layer on the board, with the attention once on the NPU and once in numpy,
and checks it. The numpy attention is the faster: 1.1–2.2x the dense layer from 288x320 with 8 to 32 clusters, slower
at 224x256 at any cluster count; but those settings lose most of the localization accuracy. Details and dead ends:
[docs/sparse_global_attention.md](../docs/sparse_global_attention.md#rk3588).

## Without Docker

Export in the vggt-mu environment (`PYTHONPATH=$PWD/vggt-mu/src`); convert in an rknn-toolkit2 environment
(Python 3.8–3.12, torch <= 2.4). The one-frame encoder needs two converter rules off, or the converter crashes. A
conversion takes about 6 minutes.

```bash
python vggt_rk3588/export_static_onnx.py --part encoder --frames 1   # -> output/vggt_rk3588/vggtmu_encoder_n1_144x256.onnx
python vggt_rk3588/export_static_onnx.py --part rest --frames 5      # -> output/vggt_rk3588/vggtmu_rest_n5_144x256.onnx
python vggt_rk3588/convert_rknn.py output/vggt_rk3588/vggtmu_encoder_n1_144x256.onnx \
    --disable-rules bypass_two_transpose swap_transpose_concat
python vggt_rk3588/convert_rknn.py output/vggt_rk3588/vggtmu_rest_n5_144x256.onnx
```

The one-window model is `export_static_onnx.py --frames 5` (default `--part full`), converted without
`--disable-rules`, and timed on the board with `benchmark_npu.py <model> <reference> --save-outputs <npz>`.

## Profiling

Per-op NPU times: `RKNN_LOG_LEVEL=4 PYTHONPATH=pylib python3 vggt_rk3588/benchmark_npu.py <model> <reference>
--warmup 1 --runs 1` (profiling inflates the times).
