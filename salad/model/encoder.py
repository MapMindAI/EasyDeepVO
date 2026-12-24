"""The frozen VGGT-μ encoder, run once per image for both pose estimation and retrieval."""

import hashlib
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class EncoderFeatures:
    patch_tokens: torch.Tensor  # (B, P, 768) normalized DINOv3 patch tokens, before encoder_proj
    class_token: torch.Tensor  # (B, 768) normalized DINOv3 class token


class SharedEncoder(nn.Module):
    """VGGT-μ with every parameter frozen and kept in eval mode, exposing the DINOv3 tokens before encoder_proj."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model.requires_grad_(False).eval()

    def train(self, mode: bool = True) -> "SharedEncoder":
        return super().train(False)

    @torch.no_grad()
    def features(self, images: torch.Tensor) -> EncoderFeatures:
        """(B, 3, H, W) RGB in [0, 1], H and W multiples of 16; normalized here, as VGGTMu.encode does."""
        model = self.model
        normalized = (images - model.mean[0]) / model.std[0]
        patch_tokens, class_token = model.encoder(normalized, cls=True)
        return EncoderFeatures(patch_tokens, class_token)

    @torch.no_grad()
    def pose_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """(..., P, 768) -> (..., P, 384): what VGGTMu.encode returns for the trunk."""
        return self.model.encoder_proj(patch_tokens)


def encoder_identifier(model: nn.Module) -> str:
    """A hash of the encoder and encoder_proj weights, to match caches and checkpoints to them."""
    digest = hashlib.sha256()
    for module in (model.encoder, model.encoder_proj):
        for name, tensor in sorted(module.state_dict().items()):
            digest.update(name.encode())
            digest.update(tensor.detach().float().cpu().numpy().tobytes())
    return f"vggtmu:{digest.hexdigest()[:16]}"


def autocast(device: torch.device, precision: str) -> torch.autocast:
    """Mixed precision for "bf16" and "fp16", none for "fp32"."""
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32)
    return torch.autocast(device.type, dtype=dtype, enabled=precision != "fp32")
