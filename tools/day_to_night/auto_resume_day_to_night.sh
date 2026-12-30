#!/usr/bin/env bash
# Start (or continue) MegaDepth day-to-night detached with auto-resume supervision.
#
# Usage:
#   bash tools/day_to_night/auto_resume_day_to_night.sh                 # batch 8, edge 512 defaults
#   bash tools/day_to_night/auto_resume_day_to_night.sh --batch-size 1  # any args are passed to process_megadepth.py
#
# - Refuses to start a duplicate if a worker is already running on the same output directory.
# - Runs detached (survives closing terminal / session) and restarts the runner after unexpected non-zero
#   crashes (waiting 30s between attempts); every restart resumes from progress.json + caption cache.
# - Exits without restarting on clean completion or graceful SIGTERM stop (exit code 0).
#
# Stop gracefully:  kill "$(cat /mnt/data/yeliu/Dev/data/MegaDepth_night_512/auto_resume.pid)"
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/environment.sh"
RUN_SCRIPT=${RUN_SCRIPT:-$SCRIPT_DIR/run_day_to_night.sh}

DEFAULT_OUTPUT=/mnt/data/yeliu/Dev/data/MegaDepth_night_512
SUPERVISE=0
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --supervise-internal)
            SUPERVISE=1
            shift
            ;;
        --output)
            OUTPUT_OVERRIDE=${2:?--output needs a path}
            ARGS+=(--output "$2")
            shift 2
            ;;
        --output=*)
            OUTPUT_OVERRIDE=${1#*=}
            ARGS+=("$1")
            shift
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done
OUTPUT=${OUTPUT_OVERRIDE:-$DEFAULT_OUTPUT}
OUTPUT=$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$OUTPUT")
LOG_FILE=${LOG_FILE:-$OUTPUT/day_to_night.log}
PID_FILE=$OUTPUT/auto_resume.pid

if [[ "$SUPERVISE" -eq 0 ]]; then
    if [[ -f "$PID_FILE" ]]; then
        OLD_PID=$(cat "$PID_FILE" 2>/dev/null || true)
        if [[ "$OLD_PID" =~ ^[0-9]+$ ]] && ps -p "$OLD_PID" -o args= 2>/dev/null | grep -q "auto_resume_day_to_night.sh.*--supervise-internal"; then
            echo "Auto-resume supervisor is already running (PID $OLD_PID); nothing to do."
            exit 0
        fi
    fi
    RUNNING=$(python3 - "$OUTPUT" <<'PY'
import os
import sys
from pathlib import Path

default_output = str(Path('/mnt/data/yeliu/Dev/data/MegaDepth_night_512').resolve())
target = sys.argv[1]
pids = []
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit():
        continue
    try:
        argv = [a.decode(errors='replace') for a in (entry / 'cmdline').read_bytes().split(b'\0') if a]
    except OSError:
        continue
    if not any(a.endswith('process_megadepth.py') for a in argv):
        continue
    out = default_output
    for i, a in enumerate(argv):
        if a == '--output' and i + 1 < len(argv):
            out = str(Path(argv[i + 1]).resolve())
        elif a.startswith('--output='):
            out = str(Path(a.split('=', 1)[1]).resolve())
    if out == target:
        pids.append(entry.name)
print(' '.join(pids))
PY
    )
    if [[ -n "$RUNNING" ]]; then
        echo "Day-to-night is already running on $OUTPUT (PID: $RUNNING); not starting a duplicate."
        exit 0
    fi
    mkdir -p "$OUTPUT"
    setsid nohup bash "$SCRIPT_DIR/auto_resume_day_to_night.sh" --supervise-internal "${ARGS[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
    SUPERVISOR_PID=$!
    echo "$SUPERVISOR_PID" > "$PID_FILE"
    echo "Started auto-resume supervisor (PID $SUPERVISOR_PID) detached."
    echo "  Log: $LOG_FILE"
    echo "  Stop gracefully: kill $(cat "$PID_FILE")"
    echo "  Check progress:  $DAY_TO_NIGHT_PYTHON $SCRIPT_DIR/check_progress.py"
    exit 0
fi

child=
sleep_pid=
stop=0
on_term() {
    stop=1
    if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; fi
    if [[ -n "$sleep_pid" ]]; then kill "$sleep_pid" 2>/dev/null || true; fi
}
trap on_term TERM INT

echo "[$(date -Is)] Supervisor started for $OUTPUT (batch args: ${ARGS[*]})"
while [[ "$stop" -eq 0 ]]; do
    bash "$RUN_SCRIPT" "${ARGS[@]}" &
    child=$!
    while true; do
        rc=0
        wait "$child" || rc=$?
        kill -0 "$child" 2>/dev/null || break
    done
    child=
    [[ "$stop" -eq 1 ]] && break
    if [[ "$rc" -eq 0 ]]; then
        echo "[$(date -Is)] Runner exited cleanly (code 0); supervisor exiting."
        exit 0
    fi
    echo "[$(date -Is)] Runner exited unexpectedly with code $rc; auto-resuming in 30s..."
    sleep 30 &
    sleep_pid=$!
    wait "$sleep_pid" || true
    sleep_pid=
done

echo "[$(date -Is)] Supervisor received stop signal; exited without restarting."
exit 0
