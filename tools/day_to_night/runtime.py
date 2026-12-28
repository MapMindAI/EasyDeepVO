"""BF16 distilled FLUX 3 editing with independent prompt expansion and text encoding."""

import os
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.logging_utils import get_logger

try:
    from .download_models import MODEL_REVISION, UPSAMPLER_REVISION
except ImportError:
    from download_models import MODEL_REVISION, UPSAMPLER_REVISION

logger = get_logger(__name__)
INFERENCE_STEPS = 16
PRECISION = 'bf16'


class FluxEditor:
    def __init__(self):
        import torch
        from diffusers import ModularPipeline
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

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
        self.upsampler_processor = AutoProcessor.from_pretrained(upsampler_directory, local_files_only=True)
        self.upsampler = Qwen3_5ForConditionalGeneration.from_pretrained(
            upsampler_directory,
            dtype=torch.bfloat16,
            device_map='cuda',
            local_files_only=True,
            attn_implementation='sdpa',
        ).eval()
        self.expand_prompt = lru_cache(maxsize=8)(self.expand_prompt)
        logger.info(
            'Loaded distilled FLUX 3: BF16, %d steps, batch size 1; %.1f GiB CUDA allocations',
            INFERENCE_STEPS,
            torch.cuda.memory_allocated() / 1024**3,
        )

    def expand_prompt(self, pixels, size, prompt):
        import torch
        from diffusers.modular_pipelines.flux3.prompt_upsampler import prepare_references, upsample_prompt

        references = prepare_references(Image.frombytes('RGB', size, pixels))
        torch.cuda.empty_cache()
        caption = upsample_prompt(
            self.upsampler, self.upsampler_processor, prompt, images=references, max_new_tokens=512
        ).strip()
        torch.cuda.empty_cache()
        if not caption:
            raise RuntimeError('Prompt expansion returned an empty caption')
        return caption

    def edit(self, image, prompt, seed, prompt_is_caption=False):
        import torch

        with torch.inference_mode():
            caption = prompt if prompt_is_caption else self.expand_prompt(image.tobytes(), image.size, prompt)
            result = self.pipeline(
                image=image,
                prompt_embeds=self.text_pipeline(prompt=caption, output='prompt_embeds'),
                generator=torch.Generator(device='cpu').manual_seed(seed),
                num_inference_steps=INFERENCE_STEPS,
                num_images_per_prompt=1,
                output='images',
            )[0]
        return result, caption
