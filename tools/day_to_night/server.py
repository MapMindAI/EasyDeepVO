"""LAN API for raw FLUX editing and the fixed day-to-night task."""

import io
import json
import sys
import threading
import time
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps, PngImagePlugin, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.logging_utils import configure_logging, get_logger

try:
    from .download_models import MODEL_ID, MODEL_REVISION
    from .runtime import INFERENCE_STEPS, PRECISION, FluxEditor
except ImportError:
    from download_models import MODEL_ID, MODEL_REVISION
    from runtime import INFERENCE_STEPS, PRECISION, FluxEditor

logger = get_logger(__name__)
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MINIMUM_EDGE = 512
MAXIMUM_EDGE = 768
DAY_TO_NIGHT_PROMPT = Path(__file__).with_name('day_to_night_prompt.txt').read_text().strip()


class UploadLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        received_bytes = 0

        async def limited_receive():
            nonlocal received_bytes
            message = await receive()
            received_bytes += len(message.get('body', b''))
            if received_bytes > MAX_UPLOAD_BYTES + 65536:
                raise HTTPException(413, 'Request exceeds the 16 MiB image limit')
            return message

        await self.app(scope, limited_receive, send)


def prepare_image(contents, maximum_edge):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(contents)) as original:
                if original.format not in {'JPEG', 'PNG', 'WEBP'}:
                    raise HTTPException(415, 'Use a JPEG, PNG or WebP image')
                if original.width * original.height > 32_000_000:
                    raise HTTPException(413, 'Image exceeds 32 megapixels')
                image = ImageOps.exif_transpose(original).convert('RGB')
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise HTTPException(413, 'Image dimensions are too large') from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(415, 'Invalid image') from error
    original_size = image.size
    if min(image.size) < 64 or max(image.size) / min(image.size) > 12:
        raise HTTPException(422, 'Image sides must be at least 64 pixels and aspect ratio at most 12:1')
    image.thumbnail((maximum_edge, maximum_edge), Image.Resampling.LANCZOS)
    return image, original_size


def create_app(editor_factory=FluxEditor):
    @asynccontextmanager
    async def lifespan(application):
        application.state.editor = await run_in_threadpool(editor_factory)
        yield

    application = FastAPI(title='FLUX 3 Day-to-night', version='1.0', lifespan=lifespan)
    application.add_middleware(UploadLimitMiddleware)
    inference_lock = threading.Lock()

    @application.get('/health')
    def health():
        return {
            'ready': hasattr(application.state, 'editor'),
            'busy': inference_lock.locked(),
            'model': MODEL_ID,
            'revision': MODEL_REVISION,
            'precision': PRECISION,
            'steps': INFERENCE_STEPS,
            'maximum_edge': MAXIMUM_EDGE,
            'batch_size': 1,
            'day_to_night_mode': 'fixed_prompt',
        }

    async def transform(upload, prompt, seed, maximum_edge, task, prompt_is_caption=False):
        if not prompt.strip() or len(prompt) > 12000:
            raise HTTPException(422, 'Prompt must contain 1–12000 characters')
        if not inference_lock.acquire(blocking=False):
            raise HTTPException(429, 'GPU is busy; retry after the current request', headers={'Retry-After': '5'})
        try:
            contents = await upload.read(MAX_UPLOAD_BYTES + 1)
            if len(contents) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, 'Image exceeds 16 MiB')

            def infer():
                image, original_size = prepare_image(contents, maximum_edge)
                started = time.monotonic()
                result, caption = application.state.editor.edit(image, prompt, seed, prompt_is_caption)
                elapsed_seconds = time.monotonic() - started
                metadata = {
                    'model': MODEL_ID,
                    'revision': MODEL_REVISION,
                    'task': task,
                    'input_prompt': prompt,
                    'caption': caption,
                    'prompt_upsampled': not prompt_is_caption,
                    'seed': seed,
                    'steps': INFERENCE_STEPS,
                    'precision': PRECISION,
                    'original_size': original_size,
                    'processed_size': image.size,
                    'output_size': result.size,
                    'elapsed_seconds': round(elapsed_seconds, 3),
                }
                information = PngImagePlugin.PngInfo()
                information.add_text('day_to_night', json.dumps(metadata))
                output = io.BytesIO()
                result.save(output, format='PNG', pnginfo=information)
                return Response(
                    output.getvalue(),
                    media_type='image/png',
                    headers={'X-Seed': str(seed), 'X-Inference-Seconds': f'{elapsed_seconds:.3f}'},
                )

            return await run_in_threadpool(infer)
        except HTTPException:
            raise
        except Exception as error:
            logger.exception('Image transformation failed')
            raise HTTPException(500, 'Image transformation failed; inspect the server journal') from error
        finally:
            await upload.close()
            inference_lock.release()

    @application.post('/v1/edit', response_class=Response)
    async def edit(
        image: UploadFile = File(...),
        prompt: str = Form(...),
        seed: int = Form(0, ge=0, le=2**32 - 1),
        maximum_edge: int = Form(MAXIMUM_EDGE, ge=MINIMUM_EDGE, le=MAXIMUM_EDGE),
        prompt_is_caption: bool = Form(False),
    ):
        return await transform(image, prompt, seed, maximum_edge, 'edit', prompt_is_caption)

    @application.post('/v1/day-to-night', response_class=Response)
    async def day_to_night(
        image: UploadFile = File(...),
        seed: int = Form(0, ge=0, le=2**32 - 1),
        maximum_edge: int = Form(MAXIMUM_EDGE, ge=MINIMUM_EDGE, le=MAXIMUM_EDGE),
    ):
        return await transform(image, DAY_TO_NIGHT_PROMPT, seed, maximum_edge, 'day-to-night')

    return application


if __name__ == '__main__':
    import uvicorn

    configure_logging()
    uvicorn.run(create_app(), host='0.0.0.0', port=8000, workers=1)
