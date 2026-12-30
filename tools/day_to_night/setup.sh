#!/usr/bin/env bash
# Reproducible local x86 environment and weight setup.
# Prerequisite: python3.12 (with venv) and aria2c on PATH (e.g. apt-get install -y aria2).
# For first-time download of the gated main checkpoint, log in to Hugging Face first
# (hf auth login, or HF_TOKEN env var) with access to black-forest-labs/flux-3-image-klein.
set -euo pipefail
day_to_night_directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$day_to_night_directory/environment.sh"

python_base=${PYTHON_BASE:-python3.12}
if [[ ! -x "$DAY_TO_NIGHT_PYTHON" ]]; then
    "$python_base" -m venv --copies "$DAY_TO_NIGHT_ENV"
fi

index_args=()
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
    index_args=(-i "$PIP_INDEX_URL")
fi

"$DAY_TO_NIGHT_PYTHON" -m pip install --no-cache-dir "${index_args[@]}" 'torch==2.9.1' 'torchvision==0.24.1'
"$DAY_TO_NIGHT_PYTHON" -m pip install --no-cache-dir "${index_args[@]}" -r "$day_to_night_directory/requirements.txt"
"$DAY_TO_NIGHT_PYTHON" -c 'import torch, torchvision; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); x = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16); assert (x @ x).is_cuda'

command -v aria2c >/dev/null || { echo 'aria2c is required on PATH for download_models.py' >&2; exit 1; }
export HF_HUB_OFFLINE=0
"$DAY_TO_NIGHT_PYTHON" - "$day_to_night_directory" <<'PY'
import os
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from download_models import MODEL_ID, MODEL_REVISION, UPSAMPLER_ID, UPSAMPLER_REVISION, download_checkpoint

jobs = [
    (
        MODEL_ID,
        MODEL_REVISION,
        Path(os.environ['FLUX_MODEL_DIRECTORY']),
        ['modular_model_index.json', 'transformer/*', 'vae/*', 'text_encoder/*', '*.md'],
    ),
    (UPSAMPLER_ID, UPSAMPLER_REVISION, Path(os.environ['FLUX_UPSAMPLER_DIRECTORY']), ['*']),
]
for model_id, revision, destination, patterns in jobs:
    marker = destination / '.verified_revision'
    if marker.is_file() and marker.read_text().strip() == revision:
        print(f'Already verified {model_id} at {destination}, skipping download')
        continue
    download_checkpoint(model_id, revision, destination, patterns)
PY
