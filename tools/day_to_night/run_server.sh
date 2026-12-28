#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/environment.sh"
exec "$deployment_directory/.venv/bin/python" "$day_to_night_directory/server.py"
