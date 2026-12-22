#!/usr/bin/env bash
# Train the SALAD head on the combined retrieval manifest, one timestamped folder per run.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-/opt/miniconda3/envs/gsplat/bin/python}"
CONFIG="${CONFIG:-salad/configs/medium.yaml}"
DATA_ROOT="${DATA_ROOT:-/mnt/data/yeliu/Dev/data/retrieval/combined/places.json}"
VAL_SETS_DIR="${VAL_SETS_DIR:-/mnt/data/yeliu/Dev/data/retrieval/combined/val_sets}"
PITTS_ROOT="${PITTS_ROOT:-/mnt/data/retrieval/pittsburgh}"
MSLS_ROOT="${MSLS_ROOT:-/mnt/data/retrieval/MSLS}"
DEVICE="${DEVICE:-cuda}"
NUM_WORKERS="${NUM_WORKERS:-24}"
OUTPUT_ROOT="${OUTPUT_ROOT:-output/salad}"

OUT="${OUTPUT_ROOT}/train_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT}"

export PYTHONPATH="/mnt/data/yeliu/Dev/vggt-mu/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

"${PYTHON}" -m salad.train \
  --config "${CONFIG}" \
  --data-root "${DATA_ROOT}" \
  --val-set "pitts30k_test:${PITTS_ROOT}:${VAL_SETS_DIR}" \
  --val-set "msls_val:${MSLS_ROOT}:${VAL_SETS_DIR}" \
  --output-dir "${OUT}" \
  --device "${DEVICE}" \
  --num-workers "${NUM_WORKERS}" \
  "$@" 2>&1 | tee "${OUT}/train.log"
