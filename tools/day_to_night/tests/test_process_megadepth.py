import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.day_to_night import check_progress, process_megadepth as pm


def test_render_progress_liveness_and_counts():
    progress = {
        'status': 'running',
        'updated_at': '2026-12-30T00:00:00+00:00',
        'mode': 'batch',
        'batch_size': 8,
        'maximum_edge': 512,
        'seed': 0,
        'completed_images': 100,
        'total_images': 200,
        'remaining_images': 100,
        'percent_complete': 50.0,
        'completed_this_run': 10,
        'failed_images_this_run': 1,
        'mean_seconds_per_image_this_run': 6.2,
        'eta_days': 0.01,
        'current_scene': '0001',
        'last_completed_image': '0001/a.jpg',
        'recent_errors': [],
    }
    text = check_progress.render_progress(progress, 5.0, [123], '/tmp/night')
    assert 'Process: RUNNING (worker PID 123)' in text
    assert 'Completed: 100 / 200 (50.0000%)' in text
    text_dead = check_progress.render_progress(progress, 500.0, [], '/tmp/night')
    assert 'Process: NOT RUNNING' in text_dead and 'file status=running' in text_dead


class FakeEditor:
    def __init__(self, fail_edits=False):
        self.fail_edits = fail_edits
        self.expand_calls = []
        self.edit_prompts = []
        self.counter = 0

    def expand_prompts(self, images, prompt=None):
        self.expand_calls.append(len(images))
        captions = []
        for _ in images:
            self.counter += 1
            captions.append(f'unique caption {self.counter} mentioning buildings {self.counter}')
        return captions

    def edit(self, image, prompt, seed, prompt_is_caption=False):
        assert prompt_is_caption is True
        if self.fail_edits:
            raise RuntimeError('simulated crash before image write')
        self.edit_prompts.append(prompt)
        return Image.new('RGB', image.size, (5, 5, 5)), prompt


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / 'MegaDepth'
    for scene, count in (('0001', 4), ('0002', 3)):
        images = root / 'Undistorted_SfM' / scene / 'images'
        images.mkdir(parents=True)
        for i in range(count):
            Image.new('RGB', (128, 96), (120, 130, 140)).save(images / f'img{i}_{scene}.jpg')
    return root


def test_batch_run_writes_outputs_and_progress(dataset, tmp_path):
    items = pm.list_images(dataset)
    editor = FakeEditor()
    out = tmp_path / 'night'
    status = pm.run_job(editor, items, out, batch_size=4, maximum_edge=64)

    progress = json.loads((out / 'progress.json').read_text())
    assert status == 'completed'
    assert editor.expand_calls == [4, 3]
    assert progress['status'] == 'completed'
    assert progress['mode'] == 'batch'
    assert progress['completed_images'] == 7
    assert progress['total_images'] == 7
    assert progress['percent_complete'] == 100.0
    for scene, path in items:
        png, sidecar = pm.result_paths(out, scene, path)
        assert png.is_file() and sidecar.is_file()
        assert json.loads(sidecar.read_text())['batch_size'] == 4


def test_resume_after_diffusion_crash_reuses_cached_captions(dataset, tmp_path):
    items = pm.list_images(dataset)
    out = tmp_path / 'night'
    crashing = FakeEditor(fail_edits=True)
    pm.run_job(crashing, items, out, batch_size=4, maximum_edge=64)
    progress = json.loads((out / 'progress.json').read_text())
    assert progress['completed_images'] == 0
    assert progress['failed_images_this_run'] == 7

    healthy = FakeEditor()
    pm.run_job(healthy, items, out, batch_size=4, maximum_edge=64)
    assert healthy.expand_calls == []
    assert len(healthy.edit_prompts) == 7
    assert json.loads((out / 'progress.json').read_text())['completed_images'] == 7


def test_partial_run_resume_expands_only_pending(dataset, tmp_path):
    items = pm.list_images(dataset)
    out = tmp_path / 'night'
    first = FakeEditor()
    pm.run_job(first, items, out, batch_size=2, maximum_edge=64, limit=3)
    assert first.expand_calls == [2, 1]
    assert json.loads((out / 'progress.json').read_text())['completed_images'] == 3

    second = FakeEditor()
    pm.run_job(second, items, out, batch_size=2, maximum_edge=64)
    assert second.expand_calls == [2, 2]
    assert json.loads((out / 'progress.json').read_text())['completed_images'] == 7


def test_non_batch_mode_and_status_cli(dataset, tmp_path, capsys):
    items = pm.list_images(dataset)[:3]
    out = tmp_path / 'night'
    editor = FakeEditor()
    pm.run_job(editor, items, out, batch_size=1, maximum_edge=64)
    assert editor.expand_calls == [1, 1, 1]
    assert json.loads((out / 'progress.json').read_text())['mode'] == 'non-batch'

    rc = pm.main(['--status', '--output', str(out)])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed['completed_images'] == 3 and printed['status'] == 'completed'
