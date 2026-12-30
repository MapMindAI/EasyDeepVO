#!/usr/bin/env bash
# Paths and runtime environment for local x86 CUDA GPUs (A100 verified).
day_to_night_directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$day_to_night_directory/../.." && pwd)
export DAY_TO_NIGHT_ENV=${DAY_TO_NIGHT_ENV:-$(dirname "$repo_root")/envs/day_to_night}
export DAY_TO_NIGHT_PYTHON="$DAY_TO_NIGHT_ENV/bin/python"
export FLUX_MODEL_DIRECTORY=${FLUX_MODEL_DIRECTORY:-/mnt/data/yeliu/Dev/day_to_night_local/models/flux-3-image-klein}
export FLUX_UPSAMPLER_DIRECTORY=${FLUX_UPSAMPLER_DIRECTORY:-/mnt/data/yeliu/Dev/day_to_night_local/models/flux-3-image-klein-pup}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=6
