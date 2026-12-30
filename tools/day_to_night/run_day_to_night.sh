#!/usr/bin/env bash
# Runs MegaDepth day-to-night directly in-process with the saved environment.
# Defaults: --batch-size 8 (batched prompt expansion); pass --batch-size 1 for non-batch.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
exec "$DAY_TO_NIGHT_PYTHON" -u "$day_to_night_directory/process_megadepth.py" "$@"
