# Repository structure

```
EasyDeepVO/
├── README.md                  Project overview and quick start
├── AGENTS.md                  Guidance for coding agents (CLAUDE.md points here)
├── LICENSE
├── pyproject.toml             black config (line length 120)
├── requirement.txt            pip dependencies (vggt-mu itself goes on PYTHONPATH)
├── docs/                      This documentation
├── artifacts/Dockerfile       Host image: VGGT-μ env + rknn-toolkit2 env (CI: .github/workflows/docker.yml)
├── artifacts/salad_requirements.txt  Extra pip dependencies of salad/ (training, tests)
├── artifacts/vggt_mu_finetune_requirements.txt  Extra pip dependencies of vggt_mu_finetune/
├── tools/day_to_night/         Local CUDA FLUX 3 Klein day-to-night MegaDepth processing
│   ├── README.md              Environment locations, setup, batch/non-batch run, progress and resume
│   ├── setup.sh               Python 3.12 venv, pinned dependencies and verified weight download
│   ├── environment.sh         Virtualenv path and model weight directories (env-overridable)
│   ├── run_day_to_night.sh    Wrapper invoking process_megadepth.py with the saved interpreter
│   ├── auto_resume_day_to_night.sh  Detached supervisor that auto-resumes crashes and avoids duplicates
│   ├── check_progress.py      Human-readable progress.json report with live process check
│   ├── requirements.txt, download_models.py  Pinned dependencies and SHA-256-checked BF16 weights
│   ├── runtime.py             Model loading, single/batched prompt expansion and editing
│   ├── process_megadepth.py   Resumable runner, caption cache, atomic progress.json and --status
│   ├── day_to_night_prompt.txt  Fixed dark-night, geometry-preserving editing instruction
│   └── tests/                Download checks and offline fake-editor resume/progress tests
│
├── vggt_mu/                   Metric VO with VGGT-μ in onnxruntime (needs the vggtmu package for its solver)
│   ├── README.md
│   ├── run_vggt_mu_onnx.py    CLI: image folder -> windows of N frames -> TUM trajectory + intrinsics.json
│   ├── export_onnx.py         CLI: VGGT-μ network -> ONNX with dynamic frames and size, checked against PyTorch
│   ├── benchmark_localization.py  CLI: query + retrieved map frames -> query pose, vs ground truth
│   ├── analyze_localization_uncertainty.py  CLI: benchmark JSON -> query confidence / covariance vs error, plots
│   ├── map_frame_selection.py Strategies that pick a query's map frames from a rough pose prior
│   ├── benchmark_map_selection.py  CLI: the same queries with each strategy's map frames, full PyTorch model
│   ├── benchmark_map_features.py  CLI: queries from precomputed map features and a few more loop steps
│   ├── make_map_selection_dataset.py  CLI: builds data/vggt_mu_map_selection from the EdgeMap localizer export
│   ├── pytorch_model.py       The PyTorch model in fp32 and its known-map conditioning
│   └── models/vggtmu.onnx     The export (git-lfs)
│
├── salad/                     SALAD place recognition head on the frozen VGGT-μ encoder (README.md)
│   ├── config.py, configs/    TrainConfig and the small / medium / large YAML files
│   ├── retrieval.py           Descriptors, exact search and recall
│   ├── train.py, evaluate.py  CLIs (python -m salad.train / salad.evaluate)
│   ├── export_onnx.py         CLI: a checkpoint's head to ONNX
│   ├── models/salad_medium_head.onnx  The exported run 6 head (git-lfs)
│   ├── model/                 encoder.py (shared frozen encoder), head.py (SALAD head), loss.py,
│   │                          checkpoint.py (loading VGGT-μ and a head), onnx_descriptor.py (exported head)
│   ├── dataset/               places.py: places index (manifest / GSV-Cities), split, sampler, validation sets
│   │   ├── feature_cache.py, extract_features.py  The cached-features format and the CLI writing it
│   │   ├── inspect_dataset.py CLI: check a dataset without training
│   │   ├── filter_places.py  CLI: places manifest without some cities (held-out scenes)
│   │   ├── prepare_colmap.py  CLI: COLMAP scenes (3DGS captures) -> places manifest by co-visibility
│   │   └── prepare_retrieval.py  CLI: retrieval datasets -> places manifests + validation sets
│   └── tests/                 pytest suite, synthetic inputs
│
├── vggt_rk3588/               VGGT-μ on the RK3588 NPU (in progress)
│   ├── README.md              Usage and progress log
│   ├── build_rknn.sh          The split RKNN models with the Docker image (export, then convert)
│   ├── export_static_onnx.py  CLI: VGGT-μ -> ONNX at one fixed (N, H, W), no control flow
│   ├── convert_rknn.py        CLI (host, rknn-toolkit2): static ONNX -> fp16 RKNN
│   ├── make_reference.py      CLI: one window of real frames + onnxruntime outputs -> npz
│   ├── benchmark_npu.py       CLI (board, rknn-toolkit-lite2): NPU time and error vs the reference
│   ├── benchmark_split_npu.py CLI (board): the split models' times (per frame, rest, pipelined) and error
│   ├── benchmark_query_npu.py CLI (board): the map-cache split's times (cache, query, per query)
│   ├── localization_query_accuracy.py  CLI: VGGTMu.query vs the full model on the localization benchmark
│   └── compare_poses.py       CLI: solved poses from the NPU outputs vs the reference
│
├── vggt_mu_finetune/          VGGT-μ fine-tuning
│   ├── head_lora/             LoRA on the camera and relative pose heads (README.md)
│   │   ├── adapters.py        LoRA as weight parametrizations, adapter checkpoints, merging
│   │   ├── train.py           CLI (torchrun): vggt-mu's training loop on the adapters
│   │   ├── validation.py      Relative pose AUC on fixed sequences of held-out scenes
│   │   ├── sweep.sh, compare_runs.py  Runs over ranks and learning rates, and their table
│   │   └── tests/             pytest suite, CPU, randomly initialized model
│   └── dataset_create/        COLMAP scenes -> VGGT-μ training dataset (README.md)
│       ├── convert_colmap_to_vggtmu.py  CLI: append scenes to a dataset, metadata only
│       ├── validate_vggtmu_dataset.py   CLI: check a dataset and its images, refresh its summary
│       ├── vggtmu_dataset.py  The dataset's files: registry, summary, atomic writes, pair statistics
│       └── tests/             pytest suite, synthetic scenes, vggt-mu's own loader
│
└── common/                    Shared helpers, imported as common.* (repo root on sys.path)
    ├── geometry.py            Rotation projection, similarity alignment to the map, map-frame covariances
    ├── logging_utils.py       Coloured logging helpers
    └── tests/test_geometry.py pytest suite (CI: .github/workflows/common-tests.yml)
```

## Ignored / generated paths

From `.gitignore`: `data/`, `output/` (every script's results, e.g. `output/vggt_mu/`,
`output/vggt_mu_localization/`), `log.txt`, `__pycache__`, `.code*`.
