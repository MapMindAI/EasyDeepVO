# MegaDepth LoRA fine-tuning on this machine

Machine-specific setup for fine-tuning VGGT-μ's pose heads (`head_lora/`) on the local MegaDepth copy.
See [head_lora/README.md](head_lora/README.md) for training settings and outputs.

## Dataset on this machine

Root: `/mnt/data/yeliu/Dev/data/MegaDepth` (on NFS mount `/mnt/data`).

- `Undistorted_SfM/`: 193 scene directories (e.g. `0000`), each with `images/` and a COLMAP model directly in
  `sparse/` (`cameras.bin`, `images.bin`, `points3D.bin`), plus `sparse-txt/`. Cameras are `PINHOLE`.
- `prep_scene_info/`: 192 precomputed `.npy` files (DKM format), plus `prep_scene_info.tar` and
  `Undistorted_SfM.tar.gz` (251 GB) and `download_megadepth.sh` in the dataset root.
- **No conversion needed.** The bundled `.npy` files already load in vggt-mu's `MegaDepthSequences`: their
  `image_paths` are relative (`Undistorted_SfM/<scene>/images/...`), resolved against `--data.root`. They contain
  `None` padding slots for unregistered image ids, but `pairs` never reference them (verified by loading a batch).
- The loader hardcodes `EXCLUDED` (benchmark scenes); of the 192 `.npy` scenes, 23 are excluded and 169 are used
  (338 covisibility graphs at the two overlap thresholds).
- COLMAP poses are camera-from-world in arbitrary SfM scale, not metres: always pass `--metric-poses False` (or
  `METRIC_POSES=False`).
- `convert_colmap_to_vggtmu.py` is not needed here and expects `sparse/0/`, which these scenes do not have.

## Environment

- GPU: 1 x NVIDIA A100 80GB visible to PyTorch.
- Python environment: `/opt/miniconda3/envs/gsplat/bin/python` (torch 2.9.1+cu128, torchvision, pycolmap, tyro,
  numpy all installed; CUDA works). `torchrun` is `/opt/miniconda3/envs/gsplat/bin/torchrun`.
- vggt-mu source: `/mnt/data/yeliu/Dev/vggt-mu` (commit `2d751cf`), must be on `PYTHONPATH`.
- Pretrained weights `vggtmu-v1.0.pt` are already cached in `/root/.cache/torch/hub/checkpoints/`, so the
  default `--weights None` loads locally.

```bash
cd /mnt/data/yeliu/Dev/EasyDeepVO
export PYTHONPATH=/mnt/data/yeliu/Dev/vggt-mu/src
PY=/opt/miniconda3/envs/gsplat/bin/python
TORCHRUN=/opt/miniconda3/envs/gsplat/bin/torchrun
```

## Train / validation split

`--data.root` and `--validation-root` must hold disjoint scenes, each with `prep_scene_info/*.npy`. Because the
`.npy` image paths are relative to the dataset root, each split directory also needs a symlink to
`Undistorted_SfM`. Build two lightweight symlink-only splits under `output/megadepth_splits/` (git-ignored):

```bash
$PY - <<'PY'
import os
from pathlib import Path
from vggtmu.train.data import EXCLUDED

src = Path("/mnt/data/yeliu/Dev/data/MegaDepth")
stems = sorted(p.stem for p in (src / "prep_scene_info").glob("*.npy") if p.stem not in EXCLUDED)
val_stems = set(stems[-10:])  # 10 held-out scenes for validation
for name, selected in (("train", [s for s in stems if s not in val_stems]), ("validation", sorted(val_stems))):
    root = Path("output/megadepth_splits").resolve() / name
    (root / "prep_scene_info").mkdir(parents=True, exist_ok=True)
    link = root / "Undistorted_SfM"
    if not link.exists():
        link.symlink_to(src / "Undistorted_SfM", target_is_directory=True)
    for stem in selected:
        dst = root / "prep_scene_info" / f"{stem}.npy"
        if not dst.exists():
            dst.symlink_to(src / "prep_scene_info" / f"{stem}.npy")
    print(name, len(selected), "scenes", root)
PY
```

## Train command

Ready-to-run script (creates the splits above under `output/megadepth_splits/` if missing, then launches training;
extra arguments go to `train.py`, and `RANK`, `LR`, `GPUS`, `RUN_NAME`, `OUT_DIR` are overridable env vars):

```bash
bash vggt_mu_finetune/run_megadepth_train.sh
# Smoke test first, under its own name: a run only resumes with the settings it was started with.
RUN_NAME=smoke bash vggt_mu_finetune/run_megadepth_train.sh --num-steps 200 --validate-every 100
```

Manual equivalent for a single-GPU LoRA run (rank 8, lr 3e-4; outputs under `output/vggt_mu_head_lora/megadepth_rank8_lr3e-4/`):

```bash
export PYTHONPATH=/mnt/data/yeliu/Dev/vggt-mu/src
export DATA_ROOT=/mnt/data/yeliu/Dev/EasyDeepVO/output/megadepth_splits/train
export VALIDATION_ROOT=/mnt/data/yeliu/Dev/EasyDeepVO/output/megadepth_splits/validation

/opt/miniconda3/envs/gsplat/bin/torchrun --standalone --nproc-per-node 1 \
    vggt_mu_finetune/head_lora/train.py \
    --name megadepth_rank8_lr3e-4 \
    --rank 8 --lr 3e-4 \
    --data.root "$DATA_ROOT" \
    --validation-root "$VALIDATION_ROOT" \
    --metric-poses False
```

Or run the learning-rate sweep (`RANKS`, `LEARNING_RATES`, `OUT_DIR` overridable):

```bash
GPUS=1 METRIC_POSES=False DATA_ROOT="$DATA_ROOT" VALIDATION_ROOT="$VALIDATION_ROOT" \
    bash vggt_mu_finetune/head_lora/sweep.sh
```

Rerun the same command to resume from `last.pt`. Defaults are 20,000 steps, 96 frames per GPU, and 8 data
workers (`--num-steps`, `--data.num-workers` adjust them). To train on the full 169-scene pool without a held-out
split, pass the dataset root directly as `--data.root /mnt/data/yeliu/Dev/data/MegaDepth` (still requires a
separate `--validation-root`).
