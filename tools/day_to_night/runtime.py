"""BF16 distilled FLUX 3 editing with independent prompt expansion and text encoding."""

import hashlib
import os
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.logging_utils import get_logger

try:
    from .download_models import MODEL_REVISION, UPSAMPLER_REVISION
    from .upsample_prompt import PromptUpsampler
except ImportError:
    from download_models import MODEL_REVISION, UPSAMPLER_REVISION
    from upsample_prompt import PromptUpsampler

logger = get_logger(__name__)
INFERENCE_STEPS = 16
PRECISION = 'bf16'


class FluxEditor:
    def __init__(self):
        import torch
        from diffusers import ModularPipeline

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('A CUDA GPU with BF16 support is required')
        directory = os.environ['FLUX_MODEL_DIRECTORY']
        upsampler_directory = os.environ['FLUX_UPSAMPLER_DIRECTORY']
        for path, revision in ((directory, MODEL_REVISION), (upsampler_directory, UPSAMPLER_REVISION)):
            marker = Path(path) / '.verified_revision'
            if not marker.is_file() or marker.read_text().strip() != revision:
                raise RuntimeError(f'Complete download_models.py before starting the server: {path}')
        blocks = ModularPipeline.from_pretrained(directory, local_files_only=True).blocks
        blocks.sub_blocks.pop('prompt_upsampler')
        text_blocks = blocks.sub_blocks.pop('text_encoder')
        logger.info('Loading text encoder and processor')
        self.text_pipeline = text_blocks.init_pipeline(directory)
        self.text_pipeline.load_components(
            pretrained_model_name_or_path=directory, local_files_only=True, dtype=torch.bfloat16
        )
        self.pipeline = blocks.init_pipeline(directory)
        logger.info('Loading image transformer and VAE')
        self.pipeline.load_components(
            pretrained_model_name_or_path=directory,
            local_files_only=True,
            dtype={'vae': torch.float32, 'default': torch.bfloat16},
        )
        for pipeline in (self.text_pipeline, self.pipeline):
            missing = [name for name in pipeline.pretrained_component_names if getattr(pipeline, name) is None]
            if missing:
                raise RuntimeError(f'Model components failed to load: {missing}')
            pipeline.to('cuda')
        logger.info('Loading prompt upsampler')
        self.prompt_upsampler = PromptUpsampler(upsampler_directory)
        self.caption_cache = OrderedDict()
        self.embedding_cache = OrderedDict()
        logger.info(
            'Loaded distilled FLUX 3: BF16, %d steps, batch size 1; %.1f GiB CUDA allocations',
            INFERENCE_STEPS,
            torch.cuda.memory_allocated() / 1024**3,
        )

    @staticmethod
    def remember(cache, key, value):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > 8:
            cache.popitem(last=False)
        return value

    def expand_prompt(self, image, prompt):
        key = hashlib.sha256(prompt.encode() + str(image.size).encode() + image.tobytes()).hexdigest()
        if key in self.caption_cache:
            self.caption_cache.move_to_end(key)
            return self.caption_cache[key]
        import torch

        torch.cuda.empty_cache()
        caption = self.prompt_upsampler.expand(image, prompt).strip()
        torch.cuda.empty_cache()
        if not caption:
            raise RuntimeError('Prompt expansion returned an empty caption')
        return self.remember(self.caption_cache, key, caption)

    def edit(self, image, prompt, seed, prompt_is_caption=False):
        import torch

        caption = prompt if prompt_is_caption else self.expand_prompt(image, prompt)
        with torch.inference_mode():
            if caption in self.embedding_cache:
                self.embedding_cache.move_to_end(caption)
                embeddings = self.embedding_cache[caption].to('cuda')
            else:
                embeddings = self.text_pipeline(prompt=caption, output='prompt_embeds')
                self.remember(self.embedding_cache, caption, embeddings.cpu())
            result = self.pipeline(
                image=image,
                prompt_embeds=embeddings,
                generator=torch.Generator(device='cpu').manual_seed(seed),
                num_inference_steps=INFERENCE_STEPS,
                num_images_per_prompt=1,
                output='images',
            )[0]
        return result, caption
