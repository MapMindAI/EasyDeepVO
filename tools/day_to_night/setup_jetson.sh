#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/environment.sh"
[[ $(uname -m) == aarch64 ]]
python3 -m venv --system-site-packages "$deployment_directory/.venv"
python="$deployment_directory/.venv/bin/python"
if ! "$python" -c 'import torch; assert torch.cuda.is_available()'; then
    "$python" -m pip install --no-cache-dir \
        'https://pypi.jetson-ai-lab.io/jp6/cu126/+f/02f/de421eabbf626/torch-2.9.1-cp310-cp310-linux_aarch64.whl'
fi
"$python" -m pip install --no-cache-dir --no-deps --ignore-requires-python \
    'https://files.pythonhosted.org/packages/6f/11/c07b85f2de44a3b554531e8f6d227082faf4cbd2715b0d35fbe64ae202be/diffusers-0.43.0-py3-none-any.whl#sha256=8afb8ff1b09d693854de0412d8bdc94fc9e6e6e4efefb2386c616f64a4dc9ac6'
"$python" -m pip install --no-cache-dir --index-url https://pypi.org/simple \
    -r "$day_to_night_directory/requirements.txt"
"$python" -c 'import torch; x = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16); assert (x @ x).is_cuda'
"$python" "$day_to_night_directory/download_models.py" \
    --model-directory "$FLUX_MODEL_DIRECTORY" --upsampler-directory "$FLUX_UPSAMPLER_DIRECTORY"
