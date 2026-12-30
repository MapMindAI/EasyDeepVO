"""Resumable MegaDepth day-to-night processing (batched or non-batch prompt expansion, direct runtime)."""

import argparse
import fcntl
import hashlib
import io
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.logging_utils import configure_logging, get_logger

try:
    from .download_models import MODEL_ID, MODEL_REVISION
    from .runtime import DAY_TO_NIGHT_PROMPT, INFERENCE_STEPS, PRECISION, FluxEditor
except ImportError:
    from download_models import MODEL_ID, MODEL_REVISION
    from runtime import DAY_TO_NIGHT_PROMPT, INFERENCE_STEPS, PRECISION, FluxEditor

logger = get_logger(__name__)
DEFAULT_INPUT_ROOT = Path('/mnt/data/yeliu/Dev/data/MegaDepth')
DEFAULT_OUTPUT_ROOT = Path('/mnt/data/yeliu/Dev/data/MegaDepth_night_512')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def atomic_write_bytes(path, data):
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_bytes(data)
    os.replace(temporary, path)


def atomic_write_json(path, payload):
    atomic_write_bytes(path, (json.dumps(payload, indent=2) + '\n').encode('utf-8'))


def load_day_image(path, maximum_edge):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert('RGB')
        original_size = image.size
        image.thumbnail((maximum_edge, maximum_edge), Image.Resampling.LANCZOS)
    return image, original_size


def result_paths(output_root, scene, image_path):
    png = output_root / scene / f'{image_path.name}.night.png'
    return png, png.with_suffix('.json')


def is_done(png, sidecar):
    return png.is_file() and sidecar.is_file() and png.stat().st_size > 0 and sidecar.stat().st_size > 0


def list_images(input_root, scenes=None):
    base = input_root / 'Undistorted_SfM'
    scene_dirs = sorted(
        path for path in base.iterdir() if path.is_dir() and (path / 'images').is_dir()
    )
    if scenes:
        wanted = set(scenes)
        scene_dirs = [path for path in scene_dirs if path.name in wanted]

    def names_for(scene_dir):
        image_dir = scene_dir / 'images'
        names = sorted(name for name in os.listdir(image_dir) if os.path.splitext(name)[1].lower() in IMAGE_SUFFIXES)
        return [(scene_dir.name, image_dir / name) for name in names]

    items = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for group in pool.map(names_for, scene_dirs):
            items.extend(group)
    return items


class CaptionStore:
    """On-disk cache of expanded captions so a kill never wastes finished prompt expansion."""

    def __init__(self, output_root, prompt_text=DAY_TO_NIGHT_PROMPT, maximum_edge=512):
        self.root = output_root / '.captions'
        self.key = hashlib.sha256(
            json.dumps({'prompt': prompt_text, 'revision': MODEL_REVISION, 'maximum_edge': maximum_edge}).encode()
        ).hexdigest()

    def get(self, scene, name):
        path = self.root / scene / f'{name}.json'
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text())
            if data.get('key') == self.key and data.get('caption'):
                return data['caption']
        except (OSError, ValueError):
            return None
        return None

    def put(self, scene, name, caption):
        destination = self.root / scene / f'{name}.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(destination, {'key': self.key, 'caption': caption})


class ProgressTracker:
    def __init__(self, output_root, selected_keys, batch_size, maximum_edge, seed, done_keys):
        self.path = output_root / 'progress.json'
        self.selected_keys = set(selected_keys)
        self.done_keys = set(done_keys)
        self.batch_size = batch_size
        self.maximum_edge = maximum_edge
        self.seed = seed
        self.started_at = utc_now()
        self.work_started_monotonic = time.monotonic()
        self.done_this_run = 0
        self.failed_this_run = 0
        self.recent_errors = []

    def record_error(self, key, message):
        self.failed_this_run += 1
        self.recent_errors = (self.recent_errors + [{'image': key, 'error': str(message)[:300]}])[-20:]

    def record_done(self, key, seconds):
        self.done_keys.add(key)
        self.done_this_run += 1

    def snapshot(self, status, current_scene=None, last_completed=None):
        completed = len(self.done_keys & self.selected_keys)
        total = len(self.selected_keys)
        elapsed_run = time.monotonic() - self.work_started_monotonic
        mean_seconds = elapsed_run / self.done_this_run if self.done_this_run else None
        remaining = max(0, total - completed)
        eta_seconds = round(mean_seconds * remaining) if mean_seconds is not None else None
        return {
            'status': status,
            'updated_at': utc_now(),
            'started_at': self.started_at,
            'mode': 'batch' if self.batch_size > 1 else 'non-batch',
            'batch_size': self.batch_size,
            'maximum_edge': self.maximum_edge,
            'seed': self.seed,
            'total_images': total,
            'completed_images': completed,
            'remaining_images': remaining,
            'percent_complete': round(100.0 * completed / total, 4) if total else 100.0,
            'completed_this_run': self.done_this_run,
            'failed_images_this_run': self.failed_this_run,
            'current_scene': current_scene,
            'last_completed_image': last_completed,
            'mean_seconds_per_image_this_run': round(mean_seconds, 2) if mean_seconds is not None else None,
            'elapsed_run_seconds': round(elapsed_run, 1),
            'eta_seconds': eta_seconds,
            'eta_days': round(eta_seconds / 86400.0, 2) if eta_seconds is not None else None,
            'recent_errors': self.recent_errors,
        }

    def write(self, status, current_scene=None, last_completed=None):
        atomic_write_json(self.path, self.snapshot(status, current_scene, last_completed))


def find_done_keys(items, output_root):
    def check(pair):
        scene, path = pair
        png, sidecar = result_paths(output_root, scene, path)
        return (f'{scene}/{path.name}', is_done(png, sidecar))

    with ThreadPoolExecutor(max_workers=32) as pool:
        return {key for key, ok in pool.map(check, items) if ok}


def run_job(
    editor,
    items,
    output_root,
    batch_size=8,
    maximum_edge=512,
    seed=0,
    limit=None,
    stop_event=None,
):
    """Process pending items; resume-safe at image and caption granularity. Returns final status string."""
    output_root.mkdir(parents=True, exist_ok=True)
    stop_event = stop_event or threading.Event()
    selected = items[:limit] if limit else items
    selected_keys = [f'{scene}/{path.name}' for scene, path in selected]
    logger.info('Checking %d selected images for existing outputs (resume scan)', len(selected))
    done_keys = find_done_keys(selected, output_root)
    todo = [pair for pair in selected if f'{pair[0]}/{pair[1].name}' not in done_keys]
    store = CaptionStore(output_root, DAY_TO_NIGHT_PROMPT, maximum_edge)
    progress = ProgressTracker(output_root, selected_keys, batch_size, maximum_edge, seed, done_keys)
    progress.write('running')
    logger.info(
        'Starting: %d selected, %d already done, %d pending; mode=%s (batch_size=%d)',
        len(selected),
        len(done_keys),
        len(todo),
        'batch' if batch_size > 1 else 'non-batch',
        batch_size,
    )

    stopped = False
    for start in range(0, len(todo), batch_size):
        if stop_event.is_set():
            stopped = True
            break
        chunk = todo[start : start + batch_size]
        keys = [f'{scene}/{path.name}' for scene, path in chunk]
        captions = {key: store.get(scene, path.name) for (scene, path), key in zip(chunk, keys)}
        missing_indices = [i for i, key in enumerate(keys) if captions[key] is None]
        chunk_images = {}

        if missing_indices:
            logger.info(
                'Expanding %d missing captions (reusing %d cached in batch)',
                len(missing_indices),
                len(keys) - len(missing_indices),
            )
            try:
                for i in missing_indices:
                    chunk_images[i] = load_day_image(chunk[i][1], maximum_edge)[0]
                missing_captions = editor.expand_prompts(
                    [chunk_images[i] for i in missing_indices], prompt=DAY_TO_NIGHT_PROMPT
                )
                if len(missing_captions) != len(missing_indices):
                    raise RuntimeError(f'Expected {len(missing_indices)} captions, got {len(missing_captions)}')
                for i, caption in zip(missing_indices, missing_captions):
                    captions[keys[i]] = caption
                    store.put(chunk[i][0], chunk[i][1].name, caption)
            except Exception as batch_error:
                logger.warning('Batch prompt expansion failed (%s); retrying missing images individually', batch_error)
                for i in missing_indices:
                    key = keys[i]
                    if captions[key] is not None:
                        continue
                    try:
                        image = chunk_images.get(i) or load_day_image(chunk[i][1], maximum_edge)[0]
                        chunk_images[i] = image
                        caption = editor.expand_prompts([image], prompt=DAY_TO_NIGHT_PROMPT)[0]
                        captions[key] = caption
                        store.put(chunk[i][0], chunk[i][1].name, caption)
                    except Exception as error:
                        logger.error('Prompt expansion failed for %s: %s', key, error)
                        progress.record_error(key, error)

        for (scene, path), key in zip(chunk, keys):
            if stop_event.is_set():
                stopped = True
                break
            if captions.get(key) is None or key in done_keys:
                continue
            try:
                started = time.monotonic()
                image, original_size = load_day_image(path, maximum_edge)
                result, used_caption = editor.edit(image, captions[key], seed, prompt_is_caption=True)
                meta = {
                    'model': MODEL_ID,
                    'revision': MODEL_REVISION,
                    'precision': PRECISION,
                    'steps': INFERENCE_STEPS,
                    'task': 'day-to-night',
                    'input_prompt': DAY_TO_NIGHT_PROMPT,
                    'caption': used_caption,
                    'prompt_upsampled': True,
                    'batch_size': batch_size,
                    'seed': seed,
                    'maximum_edge': maximum_edge,
                    'original_size': original_size,
                    'processed_size': image.size,
                    'output_size': result.size,
                    'source': str(path.resolve()),
                }
                png_path, sidecar_path = result_paths(output_root, scene, path)
                png_path.parent.mkdir(parents=True, exist_ok=True)
                information = PngImagePlugin.PngInfo()
                information.add_text('day_to_night', json.dumps(meta))
                buffer = io.BytesIO()
                result.save(buffer, format='PNG', pnginfo=information)
                atomic_write_bytes(png_path, buffer.getvalue())
                atomic_write_json(sidecar_path, meta)
                seconds = time.monotonic() - started
                progress.record_done(key, seconds)
                progress.write('running', current_scene=scene, last_completed=key)
                logger.info('Done %s (%d/%d, %.1f s)', key, len(progress.done_keys), len(selected), seconds)
            except Exception as error:
                logger.error('Diffusion failed for %s: %s', key, error)
                progress.record_error(key, error)

    if stop_event.is_set() or stopped:
        progress.write('stopped')
        logger.info('Stopped cleanly; progress saved in %s', progress.path)
        return 'stopped'
    progress.write('completed')
    logger.info('Completed: %d/%d images done', len(progress.done_keys & set(selected_keys)), len(selected))
    return 'completed'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--batch-size', type=int, default=8, help='Prompt expansion batch size; 1 = non-batch')
    parser.add_argument('--maximum-edge', type=int, default=512, help='Longest edge of resized input/output')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--scene', action='append', help='Restrict to a scene name (repeatable)')
    parser.add_argument('--limit', type=int, help='Only process the first N selected images (for tests/smoke runs)')
    parser.add_argument('--status', action='store_true', help='Print progress.json as JSON and exit (no model load)')
    args = parser.parse_args(argv)

    if args.status:
        payload = json.loads((args.output / 'progress.json').read_text())
        sys.stdout.write(json.dumps(payload, indent=2) + '\n')
        return 0
    if args.batch_size < 1:
        parser.error('--batch-size must be >= 1')

    configure_logging()
    output_root = args.output.resolve()
    lock_path = output_root / '.day_to_night.lock'
    output_root.mkdir(parents=True, exist_ok=True)
    lock_fd = open(lock_path, 'w')
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        logger.error('Another process is already writing to %s (lock %s)', output_root, lock_path)
        return 2

    stop_event = threading.Event()

    def request_stop(signum, _frame):
        logger.warning('Received signal %s; will stop after the current image', signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    editor = FluxEditor()
    items = list_images(args.input_root, args.scene)
    if not items:
        logger.error('No images found under %s', args.input_root)
        return 1
    run_job(editor, items, output_root, args.batch_size, args.maximum_edge, args.seed, args.limit, stop_event)
    return 0


if __name__ == '__main__':
    sys.exit(main())
