"""The independent, resident prompt-expansion stage of the editing pipeline."""


class PromptUpsampler:
    def __init__(self, directory):
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            directory, dtype=torch.bfloat16, device_map='cuda', local_files_only=True, attn_implementation='sdpa'
        ).eval()

    def expand(self, image, prompt):
        import torch
        from diffusers.modular_pipelines.flux3.prompt_upsampler import prepare_references, upsample_prompt

        with torch.inference_mode():
            return upsample_prompt(
                self.model, self.processor, prompt, images=prepare_references(image), max_new_tokens=512
            )
