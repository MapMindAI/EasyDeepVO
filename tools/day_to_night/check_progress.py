#!/usr/bin/env python3
"""Human-readable MegaDepth day-to-night progress report (stdlib only; reads progress.json and live processes)."""

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_OUTPUT_ROOT = Path('/mnt/data/yeliu/Dev/data/MegaDepth_night_512')


def find_running_workers(output_root):
    default_output = str(Path(DEFAULT_OUTPUT_ROOT).resolve())
    target = str(Path(output_root).resolve())
    workers = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / 'cmdline').read_bytes().split(b'\0')
            argv = [a.decode(errors='replace') for a in argv if a]
        except OSError:
            continue
        script_args = [a for a in argv if a.endswith('process_megadepth.py') and not a.endswith('check_progress.py')]
        if not script_args:
            continue
        process_output = default_output
        for i, arg in enumerate(argv):
            if arg == '--output' and i + 1 < len(argv):
                process_output = str(Path(argv[i + 1]).resolve())
            elif arg.startswith('--output='):
                process_output = str(Path(arg.split('=', 1)[1]).resolve())
        if process_output == target:
            workers.append(int(entry.name))
    return sorted(workers)


def render_progress(progress, age_seconds, workers, output_root):
    done = progress['completed_images']
    total = progress['total_images']
    percent = progress['percent_complete']
    if workers:
        process_state = f'RUNNING (worker PID {", ".join(map(str, workers))})'
    else:
        process_state = 'NOT RUNNING (stopped, killed, or still loading in another output dir)'
    lines = [
        f'Process: {process_state}',
        f'Progress file: {Path(output_root) / "progress.json"}',
        f'  file status={progress["status"]}, updated {age_seconds:.0f}s ago at {progress["updated_at"]}',
        f'Mode: {progress["mode"]} (batch_size={progress["batch_size"]}), '
        f'maximum_edge={progress["maximum_edge"]}, seed={progress["seed"]}',
        f'Completed: {done:,} / {total:,} ({percent:.4f}%) | Remaining: {progress["remaining_images"]:,}',
        f'This run: +{progress["completed_this_run"]:,} completed, {progress["failed_images_this_run"]} failed images',
    ]
    mean_s = progress.get('mean_seconds_per_image_this_run')
    if mean_s is not None:
        lines.append(f'Average speed (this run wall time incl. prompt expansion): {mean_s:.2f} s/image')
    eta_days = progress.get('eta_days')
    if eta_days is not None:
        lines.append(f'ETA at that average rate: {eta_days:.2f} days')
    if progress.get('current_scene'):
        lines.append(f'Current scene: {progress["current_scene"]}')
    if progress.get('last_completed_image'):
        lines.append(f'Last completed: {progress["last_completed_image"]}')
    errors = progress.get('recent_errors') or []
    if errors:
        lines.append(f'Recent errors ({len(errors)} shown):')
        for item in errors[-5:]:
            lines.append(f'  {item["image"]}: {item["error"]}')
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output', type=Path, default=DEFAULT_OUTPUT_ROOT, help='Output directory containing progress.json'
    )
    args = parser.parse_args(argv)

    progress_path = args.output / 'progress.json'
    workers = find_running_workers(args.output)
    if not progress_path.is_file():
        sys.stdout.write(
            f'No progress.json yet at {progress_path}\n'
            f'Live worker PIDs writing to this output: {workers or "none"}\n'
        )
        return 1
    progress = json.loads(progress_path.read_text())
    age = max(0.0, time.time() - progress_path.stat().st_mtime)
    sys.stdout.write(render_progress(progress, age, workers, args.output))
    return 0


if __name__ == '__main__':
    sys.exit(main())
