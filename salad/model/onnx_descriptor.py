"""A SALAD head exported by salad.export_onnx, run in onnxruntime."""

import json
from pathlib import Path

import onnxruntime as ort
import torch

METADATA_KEY = "salad_checkpoint"
INPUT_NAMES = ("patch_tokens", "class_token")


class OnnxDescriptor:
    """The head-only ONNX: the encoder's tokens -> unit descriptors, fp32. `info` is the checkpoint's metadata."""

    def __init__(self, path: Path, device: torch.device) -> None:
        providers = ["CUDAExecutionProvider"] if device.type == "cuda" else []
        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only: the CUDA provider warns about its host copies
        self.session = ort.InferenceSession(str(path), options, providers=providers + ["CPUExecutionProvider"])
        self.info = json.loads(self.session.get_modelmeta().custom_metadata_map[METADATA_KEY])

    def __call__(self, patch_tokens: torch.Tensor, class_token: torch.Tensor) -> torch.Tensor:
        """Same inputs as SaladHead.forward -> (B, D) descriptors on the host."""
        inputs = zip(INPUT_NAMES, (patch_tokens, class_token))
        (descriptor,) = self.session.run(None, {name: value.cpu().float().numpy() for name, value in inputs})
        return torch.from_numpy(descriptor)
