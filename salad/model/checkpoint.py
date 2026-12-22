"""Loading the frozen VGGT-μ and a trained SALAD head."""

from pathlib import Path

import torch
import torch.nn as nn

from .head import SaladConfig, SaladHead

CHECKPOINT_FORMAT = "vggtmu_salad_v1"


def load_vggtmu() -> nn.Module:
    """The released VGGT-μ weights, through EasyDeepVO's loader."""
    from vggt_mu.pytorch_model import load_model

    return load_model(steps=12)


def load_head(path: Path) -> tuple[SaladHead, dict]:
    """The SALAD head of a training checkpoint in eval mode, and the checkpoint without its training state."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    head = SaladHead(SaladConfig(**checkpoint["head_config"]))
    head.load_state_dict(checkpoint["head"])
    keep = ("head_config", "train_config", "epoch", "global_step", "best_r1", "encoder_id", "split_id")
    return head.eval(), {key: checkpoint.get(key) for key in keep}
