#!/usr/bin/env bash
# Prepare MegaDepth symlink splits and launch VGGT-μ head LoRA training on this machine.
# Extra arguments are forwarded to train.py, e.g. bash vggt_mu_finetune/run_megadepth_train.sh --num-steps 2000
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY="${PY:-/opt/miniconda3/envs/gsplat/bin/python}"
TORCHRUN="${TORCHRUN:-/opt/miniconda3/envs/gsplat/bin/torchrun}"
VGGTMU_SRC="${VGGTMU_SRC:-/mnt/data/yeliu/Dev/vggt-mu/src}"
MEGADEPTH_ROOT="${MEGADEPTH_ROOT:-/mnt/data/yeliu/Dev/data/MegaDepth}"
SPLIT_ROOT="${SPLIT_ROOT:-$PWD/output/megadepth_splits}"
VAL_SCENES="${VAL_SCENES:-10}"
GPUS="${GPUS:-1}"
RANK="${RANK:-8}"
LR="${LR:-3e-4}"
RUN_NAME="${RUN_NAME:-megadepth_rank${RANK}_lr${LR}}"
OUT_DIR="${OUT_DIR:-output/vggt_mu_head_lora}"

export PYTHONPATH="$VGGTMU_SRC${PYTHONPATH:+:$PYTHONPATH}"

MEGADEPTH_ROOT="$MEGADEPTH_ROOT" SPLIT_ROOT="$SPLIT_ROOT" VAL_SCENES="$VAL_SCENES" "$PY" - <<'PY'
import os
from pathlib import Path
from vggtmu.train.data import EXCLUDED

src = Path(os.environ["MEGADEPTH_ROOT"]).resolve()
stems = sorted(p.stem for p in (src / "prep_scene_info").glob("*.npy") if p.stem not in EXCLUDED)
if len(stems) <= int(os.environ["VAL_SCENES"]):
    raise SystemExit("Not enough MegaDepth scenes for the requested validation split")
val_stems = set(stems[-int(os.environ["VAL_SCENES"]):])
for name, selected in (("train", [s for s in stems if s not in val_stems]), ("validation", sorted(val_stems))):
    root = Path(os.environ["SPLIT_ROOT"]) / name
    (root / "prep_scene_info").mkdir(parents=True, exist_ok=True)
    link = root / "Undistorted_SfM"
    if not link.exists():
        link.symlink_to(src / "Undistorted_SfM", target_is_directory=True)
    for old in (root / "prep_scene_info").glob("*.npy"):  # of an earlier VAL_SCENES: it may be in the other split now
        if old.is_symlink() and old.stem not in selected:
            old.unlink()
    for stem in selected:
        dst = root / "prep_scene_info" / f"{stem}.npy"
        if not dst.exists():
            dst.symlink_to(src / "prep_scene_info" / f"{stem}.npy")
    print(f"{name}: {len(selected)} scenes in {root}", flush=True)
PY

exec "$TORCHRUN" --standalone --nproc-per-node "$GPUS" \
    vggt_mu_finetune/head_lora/train.py \
    --name "$RUN_NAME" \
    --rank "$RANK" --lr "$LR" \
    --out-dir "$OUT_DIR" \
    --data.root "$SPLIT_ROOT/train" \
    --validation-root "$SPLIT_ROOT/validation" \
    --metric-poses False \
    "$@"
