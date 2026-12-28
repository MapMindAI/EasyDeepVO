#!/usr/bin/env bash
day_to_night_directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
deployment_directory=$(cd "$day_to_night_directory/../.." && pwd)
export FLUX_MODEL_DIRECTORY=$deployment_directory/models/flux-3-image-klein
export FLUX_UPSAMPLER_DIRECTORY=/mnt/sdcard/day_to_night/flux-3-image-klein-pup
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=6
# Keep CUDA 12.9 pip libraries behind the JetPack CUDA 12.6 libraries.
export LD_LIBRARY_PATH="/home/dm/.local/lib/python3.10/site-packages/nvidia/cu12/lib:/usr/local/cuda-12.6/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
