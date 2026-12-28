#!/usr/bin/env bash
# One run per rank and learning rate, in sequence. Rerun it to continue: runs resume, finished ones are skipped.
# Usage: README.md. Arguments go to train.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

: "${DATA_ROOT:?}" "${VALIDATION_ROOT:?}" "${METRIC_POSES:?True if the poses are in metres, else False}"
RANKS="${RANKS:-8}"
LEARNING_RATES="${LEARNING_RATES:-1e-4 3e-4 1e-3}"
GPUS="${GPUS:-gpu}"
OUT_DIR="${OUT_DIR:-output/vggt_mu_head_lora}"

for rank in ${RANKS}; do
  for lr in ${LEARNING_RATES}; do
    torchrun --standalone --nproc-per-node "${GPUS}" vggt_mu_finetune/head_lora/train.py \
      --name "rank${rank}_lr${lr}" --rank "${rank}" --lr "${lr}" --out-dir "${OUT_DIR}" \
      --data.root "${DATA_ROOT}" --validation-root "${VALIDATION_ROOT}" --metric-poses "${METRIC_POSES}" "$@"
  done
done
python vggt_mu_finetune/head_lora/compare_runs.py "${OUT_DIR}"
