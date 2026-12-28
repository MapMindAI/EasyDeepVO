"""LAN API for raw FLUX editing and the fixed day-to-night task."""

import io
import json
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.logging_utils import configure_logging

try:
    from .download_models import MODEL_ID, MODEL_REVISION
    from .runtime import INFERENCE_STEPS, PRECISION, FluxEditor
except ImportError:
    from download_models import MODEL_ID, MODEL_REVISION
    from runtime import INFERENCE_STEPS, PRECISION, FluxEditor

MAX_REQUEST_BYTES = 16 * 1024 * 1024
MINIMUM_EDGE = 512
MAXIMUM_EDGE = 768
DAY_TO_NIGHT_PROMPT = Path(__file__).with_name('day_to_night_prompt.txt').read_text().strip()
MODEL_INFORMATION = {
    'model': MODEL_ID,
    'revision': MODEL_REVISION,
    'precision': PRECISION,
    'steps': INFERENCE_STEPS,
}


class RequestLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        received_bytes = 0

        async def limited_receive():
            nonlocal received_bytes
            message = await receive()
            received_bytes += len(message.get('body', b''))
            if received_bytes > MAX_REQUEST_BYTES:
                raise HTTPException(413, 'Request exceeds 16 MiB')
            return message

        await self.app(scope, limited_receive, send)


def prepare_image(source, maximum_edge):
    try:
        with Image.open(source, formats=('JPEG', 'PNG', 'WEBP')) as original:
            if original.width * original.height > 32_000_000:
                raise HTTPException(413, 'Image exceeds 32 megapixels')
            image = ImageOps.exif_transpose(original).convert('RGB')
    except Image.DecompressionBombError as error:
        raise HTTPException(413, 'Image exceeds 32 megapixels') from error
    except (OSError, ValueError) as error:
        raise HTTPException(415, 'Use a valid JPEG, PNG or WebP image') from error
    original_size = image.size
    if min(image.size) < 64 or max(image.size) / min(image.size) > 12:
        raise HTTPException(422, 'Image sides must be at least 64 pixels and aspect ratio at most 12:1')
    image.thumbnail((maximum_edge, maximum_edge), Image.Resampling.LANCZOS)
    return image, original_size


def create_app(editor):
    application = FastAPI(title='FLUX 3 Day-to-night', version='1.0')
    application.add_middleware(RequestLimitMiddleware)
    inference_lock = threading.Lock()

    @application.get('/health')
    def health():
        return {**MODEL_INFORMATION, 'maximum_edge': MAXIMUM_EDGE, 'busy': inference_lock.locked()}

    def transform(upload, prompt, seed, maximum_edge, task, prompt_is_caption=False):
        if not inference_lock.acquire(blocking=False):
            raise HTTPException(429, 'GPU is busy; retry after the current request', headers={'Retry-After': '5'})
        try:
            image, original_size = prepare_image(upload.file, maximum_edge)
            started = time.monotonic()
            result, caption = editor.edit(image, prompt, seed, prompt_is_caption)
            metadata = {
                **MODEL_INFORMATION,
                'task': task,
                'input_prompt': prompt,
                'caption': caption,
                'prompt_upsampled': not prompt_is_caption,
                'seed': seed,
                'original_size': original_size,
                'processed_size': image.size,
                'output_size': result.size,
                'elapsed_seconds': round(time.monotonic() - started, 3),
            }
        finally:
            inference_lock.release()
        information = PngImagePlugin.PngInfo()
        information.add_text('day_to_night', json.dumps(metadata))
        output = io.BytesIO()
        result.save(output, format='PNG', pnginfo=information)
        return Response(output.getvalue(), media_type='image/png')

    @application.post('/v1/edit', response_class=Response)
    def edit(
        image: UploadFile = File(...),
        prompt: str = Form(..., max_length=12000, pattern=r'\S'),
        seed: int = Form(0, ge=0, le=2**32 - 1),
        maximum_edge: int = Form(MAXIMUM_EDGE, ge=MINIMUM_EDGE, le=MAXIMUM_EDGE),
        prompt_is_caption: bool = Form(False),
    ):
        return transform(image, prompt, seed, maximum_edge, 'edit', prompt_is_caption)

    @application.post('/v1/day-to-night', response_class=Response)
    def day_to_night(
        image: UploadFile = File(...),
        seed: int = Form(0, ge=0, le=2**32 - 1),
        maximum_edge: int = Form(MAXIMUM_EDGE, ge=MINIMUM_EDGE, le=MAXIMUM_EDGE),
    ):
        return transform(image, DAY_TO_NIGHT_PROMPT, seed, maximum_edge, 'day-to-night')

    return application


if __name__ == '__main__':
    import uvicorn

    configure_logging()
    uvicorn.run(create_app(FluxEditor()), host='0.0.0.0', port=8000)
