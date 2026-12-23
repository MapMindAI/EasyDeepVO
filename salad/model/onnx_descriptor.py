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

    def describe(self, features) -> torch.Tensor:
        """(B, D) descriptors on the host from EncoderFeatures."""
        inputs = {"patch_tokens": features.patch_tokens, "class_token": features.class_token}
        (descriptor,) = self.session.run(None, {name: value.float().cpu().numpy() for name, value in inputs.items()})
        return torch.from_numpy(descriptor)
