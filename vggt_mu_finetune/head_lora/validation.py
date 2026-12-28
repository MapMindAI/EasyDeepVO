"""Relative pose accuracy on fixed sequences of held-out scenes (the AUC of vggt-mu's benchmarks/relpose.py)."""

import numpy as np
import torch
from vggtmu import VGGTMu
from vggtmu.benchmarks.metrics import auc, relative_pose_errors
from vggtmu.geometry import encoding_to_camera, trajectory_scale
from vggtmu.solver import solve
from vggtmu.train.data import Batch, DataConfig, MegaDepthSequences
from vggtmu.train.loss import LossConfig, relative_pose_loss, target_encoding

NUM_SEQUENCES = 200
NUM_FRAMES = 10
AUC_DEGREES = (3, 5, 30)


class ValidationSequences(MegaDepthSequences):
    """The same sequences on every pass: one seed per sequence, no color augmentation, no scene mixing."""

    def __init__(self, cfg: DataConfig, length: int) -> None:
        np.random.seed(0)  # upstream subsamples the pairs of large scenes with the global generator
        super().__init__(cfg, length)
        self.augment = torch.nn.Identity()
        self.image_hw = (round(cfg.resolution * 0.75 / 16) * 16, cfg.resolution)

    def __getitem__(self, index: int) -> Batch:
        return self.sequence(index, NUM_FRAMES, self.image_hw, np.random.default_rng(index))


def load_validation_batches(cfg: DataConfig, length: int = NUM_SEQUENCES) -> list[Batch]:
    """One sequence per batch, about 1.2 GB in all at the defaults."""
    dataset = ValidationSequences(cfg, length)
    loader = torch.utils.data.DataLoader(dataset, num_workers=cfg.num_workers, collate_fn=Batch.collate)
    # Cloned: every tensor from a worker holds a file descriptor for as long as it lives.
    return [Batch(*(t.clone() for t in vars(batch).values())) for batch in loader]


@torch.no_grad()
def validate(
    model: VGGTMu, batches: list[Batch], cfg: LossConfig, device: torch.device
) -> tuple[dict[str, float], list, list]:
    """Mean metrics without conditioning, and the predicted and the true log scale of each sequence."""
    aucs, losses, predicted, truth = [], [], [], []
    for batch in batches:
        batch = batch.to(device)
        out = model(batch.images)
        unit = trajectory_scale(batch.poses)
        same = torch.ones_like(out["rel_conf"], dtype=torch.bool)
        target = target_encoding(batch, unit)
        losses.append(relative_pose_loss(out, target, same, ~same, cfg).item())
        extrinsics, _ = encoding_to_camera(solve(out, "averaging"), batch.images.shape[-2:])
        rotation, translation = relative_pose_errors(extrinsics[0].cpu().numpy(), batch.poses[0, :, :3].cpu().numpy())
        aucs.append([auc(np.maximum(rotation, translation), degrees) for degrees in AUC_DEGREES])
        predicted.append(out["log_scale"].item())
        truth.append(unit.clamp_min(1e-6).log().item())
    metrics = {f"auc_{degrees}": float(value) for degrees, value in zip(AUC_DEGREES, np.mean(aucs, axis=0))}
    metrics["pose_loss"] = float(np.mean(losses))
    return metrics, predicted, truth
