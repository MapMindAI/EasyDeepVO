# vggt_mu

Metric visual odometry with [VGGT-μ](https://github.com/davnords/vggt-mu) (120M parameters, pose-only) exported to
ONNX and run in onnxruntime. Benchmark against DA3: [wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-vs-DA3).

| File | What it does |
| --- | --- |
| `run_vggt_mu_onnx.py` | Runs a folder of images through the model in windows of N frames sharing one frame; writes a TUM trajectory in metres and per-frame intrinsics |
| `benchmark_localization.py` | Localizes query frames from their retrieved map frames (known poses) and scores them against ground truth and the EdgeMap localizer |
| `analyze_localization_uncertainty.py` | Checks the confidence and covariance of the benchmark's query poses against the ground-truth error: confidence vs error, chi-squared coverage, whitened-error plots |
| `map_frame_selection.py` | Strategies that pick a query's map frames from a rough pose prior: distance, covisibility, coverage, baseline, retrieval |
| `benchmark_map_selection.py` | Localizes the same queries with each strategy's map frames and compares their accuracy |
| `benchmark_map_features.py` | Localizes queries from map frame features computed offline (whole map or small groups) plus a few loop steps, against the normal model |
| `sparse_global_attention.py` | Training-free sparse global attention for the PyTorch model, off by default; `global_attention.yaml` has its options |
| `benchmark_global_attention.py` | Compares sparse with dense global attention: pose accuracy, latency per stage, peak memory |
| `analyze_attention_mass.py` | Share of each query's dense attention weight in its top keys, the sparse selection and fixed key sets, per loop step and head |
| `pytorch_model.py` | Loads the PyTorch model in fp32 and conditions it on known map poses; shared with `vggt_rk3588/` |
| `export_onnx.py` | Exports the VGGT-μ network with a dynamic frame count and image size and optional known poses and focal lengths, and checks it against PyTorch at several shapes |
| `models/vggtmu.onnx` | The export (461 MiB, git-lfs) |

The ONNX graph is the network only (encoder, looped trunk, heads, fp32) and takes `images` (1, N, 3, H, W) in
[0, 1], with H and W multiples of 16. The pose solver stays in Python and comes from the `vggtmu` package, so
running needs onnxruntime, torch, scipy and vggt-mu:

```bash
pip install onnxruntime-gpu  # or onnxruntime
git clone https://github.com/davnords/vggt-mu && export PYTHONPATH=$PWD/vggt-mu/src
```

## Run

```bash
python vggt_mu/run_vggt_mu_onnx.py --image-dir /path/to/images --output-dir output/vggt_mu
```

Images are center-cropped to `--width` x `--height` (default 256x144, the most accurate windowed setup in the
benchmark; 256x256 uses the full frame of square images) and run in windows of `--frames` (default 5). `--step`,
`--max-frames` and `--providers` select frames and onnxruntime providers.

Keep windows to about 32 frames or fewer: the exported global attention has no fused kernel, so its memory is
quadratic in N x tokens per frame.

## Localization benchmark

```bash
python vggt_mu/benchmark_localization.py --data-root ../data  # -> output/vggt_mu_localization/
```

Each query runs with the map frames retrieved for it (N varies per query); the module docstring has the method.
`--conditioning` sets what the model gets besides the images:
- `none` (default): nothing. The map poses then place the query in the world, at the scale fitted to the map
  frames (the model's own metric scale was 1.5x off indoors).
- `focals`, `poses` or `poses+focals`: the metric map poses and/or the focal lengths of all images, as in vggt-mu's
  localization protocol. With poses the model returns the query pose in the map frame. The query's pose is never
  given.

Methods: VGGT-μ (`vggt_mu`), the EdgeMap localizer, and the top-ranked map frame's pose (`top1`).
Images are center-cropped to `--width` x `--height` (default 144x256, the 256x144 crop turned to portrait; 224x256
was more accurate on 544x640 frames, and 272x320 keeps them whole). Writes:
- a CSV per pair, with the errors and the VGGT-μ query pose of each query;
- `<pair>/<query frame>.json`, the network outputs for fusion, in the map frame and metres:
  - the poses and focal lengths given and predicted;
  - per pair of images, the relative pose with its confidence and 6x6 covariance;
  - the query pose with a 6x6 covariance fused from the map-to-query edges (it treats them as independent, so it
    is too small: about 2.3x in sigma on the 224x256 run);
- `summary.md` / `summary.json`: recall at 0.25 m / 2°, 0.5 m / 5° and 1 m / 10° and median errors, per pair, per
  pair on the frames the localizer got right, and overall. Results: [wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-Localization).

To check how well the query pose's confidence and covariance predict its error (Spearman correlations, chi-squared
coverage, and the error whitened by the covariance, so a calibrated one puts the ground truth inside the unit circle
39% of the time):

```bash
python vggt_mu/analyze_localization_uncertainty.py output/vggt_mu_localization  # -> output/vggt_mu_localization_uncertainty/
```

## Map frame selection benchmark

```bash
python vggt_mu/benchmark_map_selection.py  # data/vggt_mu_map_selection -> output/vggt_mu_map_selection/
```

Runs the full PyTorch model on each query with the map frames every strategy of `map_frame_selection.py` picks; the
module docstrings have the strategies, the method and the dataset layout. `--priors` sets the prior's error as
METRES:DEGREES (default 1:15), `--counts` the map frames per query (default 5), `--query-step` the share of queries
used (default every 5th), and `--pairs` / `--strategies` a subset. `--previous-query image pose` also runs each
strategy with the last query's image added, without its pose and with the pose estimated for it; the last query is at
least `--previous-min-delta` METRES:DEGREES away (default 0.5:15, either one is enough).

Writes `results.csv` (picked frames, pose and errors per run; rows already there are not run again, so use a new
`--output-dir` after changing the model, the image size, `--previous-min-delta` or a strategy) and `summary.md` (recall
and median errors, with the queries no map frame is near scored apart).

## Precomputed map features benchmark

```bash
python vggt_mu/benchmark_map_features.py  # data/vggt_mu_map_selection -> output/vggt_mu_map_features/
```

Runs the map through the trunk once offline, then localizes each query with the stored states of `--count` map frames
(default 4) and m more loop steps (`--join-steps`). The module docstring has the ways to join the query and the sources
of map features: the whole map (`--map-frames` keyframes, default 500) or groups of `--count` frames. Writes
`results.csv` and `summary.md`. The stored states of 500 frames take about 4.5 GiB of host memory. Results: [wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-Precomputed-Map-Features).

## Sparse global attention

```bash
python vggt_mu/benchmark_global_attention.py --stages budget filter  # data/vggt_mu_front_640x544 -> output/vggt_mu_global_attention/
```

PyTorch only. Worth it from about 32 frames at 256x256; with fewer tokens dense attention is as fast or faster.
Options, decisions and differences from ASAP-3R: [docs/sparse_global_attention.md](../docs/sparse_global_attention.md).
`--runs 0` skips latency and `--no-accuracy` accuracy. `benchmark_map_selection.py --global-attention <yaml>` runs the
localization benchmark with it. `analyze_attention_mass.py` measures how much of each query's dense attention weight
its top keys and the sparse key sets hold (`--frames`, `--size`, `--windows` per sequence). Results: [wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-Sparse-Global-Attention).

## Export

```bash
python vggt_mu/export_onnx.py  # -> vggt_mu/models/vggtmu.onnx
```

The ONNX inputs are the images and vggt-mu's optional conditioning on known poses and focal lengths, as tensors:
all zeros means none (`conditioning_inputs` in `run_vggt_mu_onnx.py`).
The export check feeds random images, which amplify fp32 rounding: expect differences up to about 1e-2 of an
output's range there, against about 1e-6 on real images.

## ONNX vs PyTorch

Same poses as the PyTorch model (ATE equal to 3 decimals), 2-13% faster on GPU and up to 1.5x on CPU:
[wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-vs-DA3#onnx-vs-pytorch).

## License

VGGT-μ is MIT (Copyright (c) 2026 David Nordström). Its DINOv3 encoder weights, included in the ONNX file, are
under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).
