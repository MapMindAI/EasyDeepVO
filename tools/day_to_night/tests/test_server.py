import io
import json
import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.day_to_night import server


class FakeEditor:
    def __init__(self):
        self.calls = []

    def edit(self, image, prompt, seed, prompt_is_caption=False):
        self.calls.append((image.size, prompt, seed, prompt_is_caption))
        return image, f'Expanded: {prompt}'


@pytest.fixture
def api():
    editor = FakeEditor()
    with TestClient(server.create_app(lambda: editor)) as client:
        yield client, editor


def image_bytes(size=(1000, 563), format='PNG'):
    contents = io.BytesIO()
    Image.new('RGB', size, (120, 140, 160)).save(contents, format=format)
    return contents.getvalue()


def test_preset_and_provenance(api):
    client, editor = api
    response = client.post('/v1/day-to-night', files={'image': ('day.png', image_bytes())}, data={'seed': 42})
    assert response.status_code == 200
    assert editor.calls == [((768, 432), server.DAY_TO_NIGHT_PROMPT, 42, False)]
    with Image.open(io.BytesIO(response.content)) as image:
        assert image.size == (768, 432)
        metadata = json.loads(image.info['day_to_night'])
    assert metadata['original_size'] == [1000, 563]
    assert metadata['steps'] == 16
    assert metadata['seed'] == 42
    assert metadata['task'] == 'day-to-night'
    assert metadata['prompt_upsampled']


def test_raw_prompt_and_caption_passthrough(api):
    client, editor = api
    response = client.post(
        '/v1/edit',
        files={'image': ('day.png', image_bytes((333, 517)))},
        data={'prompt': 'A complete caption', 'prompt_is_caption': 'true', 'maximum_edge': 512},
    )
    assert response.status_code == 200
    assert editor.calls == [((330, 512), 'A complete caption', 0, True)]


@pytest.mark.parametrize(
    'route,data,status',
    [
        ('/v1/edit', {}, 422),
        ('/v1/edit', {'prompt': '  '}, 422),
        ('/v1/edit', {'prompt': 'x' * 12001}, 422),
        ('/v1/day-to-night', {'seed': -1}, 422),
        ('/v1/day-to-night', {'maximum_edge': 1024}, 422),
    ],
)
def test_invalid_parameters(api, route, data, status):
    client, editor = api
    response = client.post(route, files={'image': ('day.png', image_bytes())}, data=data)
    assert response.status_code == status
    assert not editor.calls


@pytest.mark.parametrize('contents,status', [(b'not an image', 415), (image_bytes((32, 32)), 422)])
def test_invalid_images(api, contents, status):
    client, editor = api
    response = client.post('/v1/day-to-night', files={'image': ('day.png', contents)})
    assert response.status_code == status
    assert not editor.calls


def test_large_upload_rejected_and_lock_released(api, monkeypatch):
    client, editor = api
    monkeypatch.setattr(server, 'MAX_UPLOAD_BYTES', 100)
    response = client.post('/v1/day-to-night', files={'image': ('day.png', b'x' * 200)})
    assert response.status_code == 413
    monkeypatch.setattr(server, 'MAX_UPLOAD_BYTES', 16 * 1024 * 1024)
    response = client.post('/v1/day-to-night', files={'image': ('day.png', image_bytes((64, 64)))})
    assert response.status_code == 200
    assert not client.get('/health').json()['busy']


def test_streamed_request_limit(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(server, 'MAX_UPLOAD_BYTES', 100)
    response = client.post('/v1/day-to-night', files={'image': ('day.png', b'x' * 100000)})
    assert response.status_code == 413


def test_concurrent_requests_are_rejected():
    entered = threading.Event()
    finish = threading.Event()

    class BlockingEditor(FakeEditor):
        def edit(self, *arguments):
            entered.set()
            assert finish.wait(5)
            return super().edit(*arguments)

    with TestClient(server.create_app(BlockingEditor)) as client:
        responses = []
        worker = threading.Thread(
            target=lambda: responses.append(
                client.post('/v1/day-to-night', files={'image': ('day.png', image_bytes())})
            )
        )
        worker.start()
        try:
            assert entered.wait(5)
            assert client.get('/health').json()['busy']
            response = client.post('/v1/day-to-night', files={'image': ('day.png', image_bytes())})
            assert response.status_code == 429
            assert response.headers['retry-after'] == '5'
        finally:
            finish.set()
            worker.join(5)
        assert responses[0].status_code == 200
        assert not client.get('/health').json()['busy']


def test_inference_failure_releases_lock():
    class FailingEditor(FakeEditor):
        def edit(self, *arguments):
            raise RuntimeError('test failure')

    with TestClient(server.create_app(FailingEditor)) as client:
        response = client.post('/v1/day-to-night', files={'image': ('day.png', image_bytes())})
        assert response.status_code == 500
        assert not client.get('/health').json()['busy']
