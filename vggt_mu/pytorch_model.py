"""VGGT-μ in PyTorch fp32, and its conditioning to localize a query against map frames of known pose."""

import dataclasses

import numpy as np
import torch
from vggtmu import VGGTMu
from vggtmu.conditioning import Conditioning, build_conditioning


def load_model(steps: int) -> VGGTMu:
    """The released weights, run with `steps` loop steps and without vggt-mu's mixed precision on CUDA."""
    model = VGGTMu.from_pretrained().float().eval()
    model.cfg = dataclasses.replace(model.cfg, steps=steps)
    model._autocast = lambda images: torch.autocast("cpu", enabled=False)
    return model


def known_map_conditioning(
    map_c2w: np.ndarray, input_K: np.ndarray, image_hw: tuple[int, int]
) -> tuple[Conditioning, torch.Tensor, np.ndarray]:
    """For the R map frames then the images of unknown pose (the query last), N in all, with every focal length known:
    the conditioning, the (1, N, 4, 4) world-to-camera poses for solve_window (placeholders where unknown), and the mean
    map camera centre that both are relative to."""
    centre = map_c2w[:, :3, 3].mean(0)
    local_c2w = np.tile(np.eye(4), (len(input_K), 1, 1))
    local_c2w[: len(map_c2w)] = map_c2w
    local_c2w[: len(map_c2w), :3, 3] -= centre
    poses_w2c = torch.from_numpy(np.linalg.inv(local_c2w)).float()[None]
    is_map = torch.arange(len(local_c2w))[None] < len(map_c2w)
    cond = build_conditioning(
        poses_w2c,
        torch.from_numpy(input_K).float()[None],
        image_hw,
        is_map,
        torch.ones_like(is_map),
        torch.tensor([True]),
    )
    return cond, poses_w2c, centre
