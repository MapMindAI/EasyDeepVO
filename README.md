# EasyDeepVO

Metric visual odometry with [VGGT-μ](https://github.com/davnords/vggt-mu) exported to ONNX and run in onnxruntime,
in fixed-N windows chained by shared frames, plus a localization benchmark against known map poses.

* Docs: [docs/](docs/README.md) — [repo structure](docs/repo_structure.md), [development](docs/development.md)
* Agent guide: [AGENTS.md](AGENTS.md)
* The DepthAnything3 (DA3) code (real-time SLAM, DA3-only VO, COLMAP-posed MVS, benchmarks, RDK X5 deployment) is
  archived in release [da3-v1.0](https://github.com/MapMindAI/EasyDeepVO/releases/tag/da3-v1.0).

# Build environment

```
pip install -r requirement.txt
git clone https://github.com/davnords/vggt-mu && export PYTHONPATH=$PWD/vggt-mu/src
```

# VGGT-μ VO (ONNX)

Faster and, with a 16:9 crop, more accurate than DA3 base on our sequences
([benchmark](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-vs-DA3)).

```
python vggt_mu/run_vggt_mu_onnx.py --image-dir /path/to/images --frames 5 --width 256 --height 144
```

* [See detailed read me](vggt_mu/README.md)

# VGGT-μ place recognition (SALAD)

A SALAD head trained on the frozen VGGT-μ encoder, for map frame retrieval from the same encoder pass as pose
estimation: [salad/README.md](salad/README.md).

To prepare COLMAP reconstructions as VGGT-μ training data: [vggt_mu_finetune/dataset_create/README.md](vggt_mu_finetune/dataset_create/README.md).
To fine-tune its pose heads with LoRA on them: [vggt_mu_finetune/head_lora/README.md](vggt_mu_finetune/head_lora/README.md).

# VGGT-μ on RK3588 (in progress)

* [vggt_rk3588/README.md](vggt_rk3588/README.md)

# Day-to-night dataset images

Local CUDA execution of distilled FLUX 3 Klein with a fixed day-to-night preset, batched or non-batch prompt
expansion, and resumable MegaDepth processing with a `progress.json` status file:
[tools/day_to_night/README.md](tools/day_to_night/README.md).
