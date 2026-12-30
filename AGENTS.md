# AGENTS.md

Mandatory rules for AI coding agents (and humans) contributing to this repo. Direct user instructions win; flag
the conflict when they do.

## Rules

1. **Read the docs before starting a task**: this file, then the relevant README and `docs/` page (see
   [Docs map](#docs-map)).
2. **Update the docs after changing code**: the matching README, `docs/`, and this file when a folder, entry
   point, CLI flag, default, or convention changes.
3. **Run the simplify skill before opening a PR.** Once the diff is functionally complete, run `/simplify`. Apply
   the legitimate findings; note false positives in the PR summary.
4. **Run the `common/` tests (see [Tests](#tests)) before pushing to a PR or opening one** whenever the change
   touches `common/` or code that calls it.
5. **Keep prose and comments concise.**
   - Docs: tight prose. One sentence beats two. Cut hedges, narration, and sentences that restate a heading.
   - Code comments: only when a reader can't derive the why from the identifiers and structure. No comments that
     restate the code, narrate the task, or reference the PR or a caller. One short line, not a paragraph.
6. **Destructive-action discipline.** No force-push, `git reset --hard`, branch deletion or `--no-verify` without
   explicit user confirmation in the session. In addition:
   - The VGGT-μ export `vggt_mu/models/vggtmu.onnx` and the SALAD head `salad/models/salad_medium_head.onnx` are
     tracked with git-lfs (`.gitattributes`). Write other derived models, including RKNN models, under the
     git-ignored `output/`.
   - Never commit or overwrite anything under `data/` or `output/` unless the user asks: they hold
     local datasets and results, not repo content.
7. **Scope discipline.**
   - Keep a change within one application folder unless asked otherwise. Broad reshuffles ship as their own PR;
     a drive-by in files you already touch is fine.
   - No backwards-compatibility shims or feature flags for hypothetical callers. Change every call site in the
     same PR.
   - Hoist duplicated logic into a shared helper in the same PR when the lift is small and stays within the files
     you touch plus one new helper file.
8. **Prefer the simplest design that solves the concrete problem.** No abstraction layers, knobs, extension
   points or pluggable backends "in case we need them later". Drop the "this also lets us…" bullet from designs
   and reviews.
9. **Name things fully; avoid abbreviations** in modules, directories, classes, functions, fields and variables.
   Keep only standard short forms (`src`, `docs`, `id`, unit suffixes like `_ms`, `json`, `url`) and established
   domain terms (`c2w` / `w2c`, `K`, `ATE`, `RPE`, `onnx`). When in doubt, spell it out.

## What this repo is

EasyDeepVO is metric visual odometry with VGGT-μ exported to ONNX and run in onnxruntime. Its training code is
the SALAD retrieval head on the frozen encoder (`salad/`) and LoRA fine-tuning of the pose heads
(`vggt_mu_finetune/head_lora/`); the pose solver comes from the
[vggt-mu](https://github.com/davnords/vggt-mu) package on `PYTHONPATH`.
The earlier DepthAnything3 (DA3) code (`da3_slam/`, `da3_mvs/`, `da3_vo/`, `benchmark/`, `rdk/`) is archived in
release [da3-v1.0](https://github.com/MapMindAI/EasyDeepVO/releases/tag/da3-v1.0); don't re-add it here.

| Folder | What it does | Entry point |
| --- | --- | --- |
| `vggt_mu/` | Metric VO with VGGT-μ: windows of N frames in onnxruntime, vggt-mu's pose solver; localization, map frame selection and precomputed map feature benchmarks; ONNX export | `python vggt_mu/run_vggt_mu_onnx.py ...` |
| `salad/` | SALAD place recognition head on the frozen VGGT-μ encoder: GSV-Cities training, retrieval evaluation, feature cache | `python -m salad.train ...` |
| `vggt_rk3588/` | VGGT-μ on the RK3588 NPU: static ONNX, RKNN conversion (per-frame encoder, rest), on-board benchmarks (in progress) | `python vggt_rk3588/benchmark_npu.py ...` (on the board) |
| `vggt_mu_finetune/dataset_create/` | COLMAP scenes -> metadata-only training dataset for vggt-mu's loader: incremental converter, validator | `python vggt_mu_finetune/dataset_create/convert_colmap_to_vggtmu.py ...` |
| `vggt_mu_finetune/head_lora/` | LoRA fine-tuning of VGGT-μ's camera and relative pose heads on those datasets, encoder and trunk frozen; rank / learning rate sweep | `bash vggt_mu_finetune/head_lora/sweep.sh` |
| `artifacts/` | `Dockerfile`: host image with the VGGT-μ env and an rknn-toolkit2 env (CI: `docker.yml`) | `docker build -f artifacts/Dockerfile .` |
| `common/` | Shared helpers: `geometry.py` (pose alignment, map-frame covariances), `logging_utils.py` | imported |
| `tools/day_to_night/` | Local CUDA FLUX 3 Klein BF16 day-to-night preset, batched/non-batch prompt expansion, resumable MegaDepth runner | `bash tools/day_to_night/run_day_to_night.sh` |

Shared helpers go in `common/`, imported as `common.*` after a `sys.path` bootstrap to the repo root (see
`vggt_mu/benchmark_localization.py`); keep it to numpy and the standard library. Read `docs/repo_structure.md` for a file-by-file map.

## Setup

```bash
pip install -r requirement.txt
git clone https://github.com/davnords/vggt-mu && export PYTHONPATH=$PWD/vggt-mu/src
```

## Running

Run scripts from the repo root; see `vggt_mu/README.md`. `data/` and `output/` are git-ignored. Do not commit
datasets or outputs.

## Tests

`common/` tests (numpy only; CI runs them on PRs that change `common/`):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q common/tests
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids failures from globally installed pytest plugins (e.g. ROS `launch`
plugins). `salad/` has its own suite (`python -m pytest -q salad/tests`, needs vggt-mu and
`artifacts/salad_requirements.txt`), and so does `vggt_mu_finetune/dataset_create/` (`python -m pytest -q
vggt_mu_finetune/dataset_create/tests`, needs `artifacts/vggt_mu_finetune_requirements.txt`, and vggt-mu for the loader
tests) and `vggt_mu_finetune/head_lora/` (`python -m pytest -q vggt_mu_finetune/head_lora/tests`, needs both; the
training loop itself is untested); the rest of `vggt_mu/` has no automated tests: say so when you change it rather than
claiming it is verified.

`tools/day_to_night/` tests inject the image editor (Pillow/pytest dependencies; no weights or
CUDA): `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tools/day_to_night/tests common/tests`.

## Code conventions

- **Formatting**: `black`, line length 120, string normalization off (see `pyproject.toml`). Keep existing
  quote style.
- **Imports work two ways**. Modules use a `try: from .x import ...` / `except ImportError: from x import ...`
  pattern so a file runs both as a package member and as a script. Keep that pattern when adding imports.
  Exception: `salad/` is a package (subpackages `model/`, `dataset/`) run with `python -m salad.<module>` from the
  repo root; it imports `vggt_mu.*` and `common.*` absolutely, so the repo root must be on `sys.path`.
- **Logging**: use `get_logger(__name__)` from `common.logging_utils`; call `configure_logging()` only in
  `__main__` blocks. No `print`.
- **Pose conventions**: pose names always carry the direction suffix (`_c2w`, `_w2c`). Intrinsics are 3x3 `K` in
  pixels of the image they belong to; when cropping or resizing images, map `K` accordingly.
- The VGGT-μ ONNX takes `images` (1, N, 3, H, W) in [0, 1] with H and W multiples of 16; keep windows to about
  32 frames (attention memory is quadratic in N x tokens per frame).

## Docs map

- `README.md` – project overview and quick start
- `vggt_mu/README.md` – VGGT-μ ONNX export, VO and localization benchmark
- `salad/README.md` – SALAD head: training, evaluation, feature cache, SALAD map frame selection
- `vggt_mu_finetune/dataset_create/README.md` – COLMAP to VGGT-μ training dataset: usage, metadata, distortion
  handling, loader behaviour
- `vggt_mu_finetune/head_lora/README.md` – LoRA fine-tuning of the pose heads: sweep, settings and their sources, metric
  scale
- `docs/salad_dataset_format.md` – SALAD training places manifest format (`places.json`) and its dataloader
- `docs/README.md` – index of the docs below
- `docs/repo_structure.md` – directory and file map
- `docs/development.md` – environment, tests, style, known gaps
- `tools/day_to_night/README.md` – local GPU setup, MegaDepth batch/non-batch runner, resume and progress file; tests in `tools/day_to_night/tests/`
- `docs/day_to_night_deployment.md` – local A100 environment, model settings and verification
- `docs/localization_benchmark_dataset.md` – localization benchmark pairs, their source sessions, sessions to hold
  out of training
- `docs/salad_progress.md` – SALAD status, verification log, next steps
- `docs/vggt_rk3588_progress.md` – RK3588 step-by-step log, dead ends, next steps
- Benchmark results live on the wiki, not in the repo: [VGGT-μ vs DA3](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-vs-DA3), [VGGT-μ Localization](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-Localization), [VGGT-μ Precomputed Map Features](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-Precomputed-Map-Features), [VGGT-μ on the RK3588 NPU](https://github.com/MapMindAI/EasyDeepVO/wiki/Benchmark---VGGT-mu-RK3588).
  Charts go to the wiki's `images/`; don't commit them here.
