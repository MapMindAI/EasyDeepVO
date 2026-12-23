"""SALAD aggregation head (Izquierdo and Civera, CVPR 2024) on VGGT-μ's DINOv3 tokens.

Written from the paper's formulation: local features and cluster scores from MLPs on the patch tokens, soft assignment
by log-domain Sinkhorn optimal transport with a learnable dustbin, aggregation into one L2-normalized vector per
cluster, and an MLP on the class token as global scene token. The descriptor is
[normalized token (token_dim) | clusters flattened channel-major (cluster_dim x num_clusters)], L2-normalized,
the same layout as the official implementation.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class SaladConfig:
    num_clusters: int = 32
    cluster_dim: int = 64
    token_dim: int = 64
    input_dim: int = 768
    hidden_dim: int = 512
    dropout: float = 0.3
    sinkhorn_iterations: int = 3
    dustbin_initial_score: float = 1.0

    @property
    def descriptor_dim(self) -> int:
        return self.num_clusters * self.cluster_dim + self.token_dim


PRESETS = {
    "small": SaladConfig(num_clusters=16, cluster_dim=64, token_dim=64),
    "medium": SaladConfig(num_clusters=32, cluster_dim=64, token_dim=64),
    "large": SaladConfig(num_clusters=64, cluster_dim=128, token_dim=256),
}


def log_sinkhorn(scores: torch.Tensor, dustbin_score: torch.Tensor, iterations: int) -> torch.Tensor:
    """(B, K, P) cluster scores of P patches -> (B, K + 1, P) log transport plan, the dustbin last.

    Each patch carries a mass of 1 and each cluster receives 1; the dustbin takes the remaining P - K.
    """
    batch, num_clusters, num_patches = scores.shape
    if num_patches <= num_clusters:
        raise ValueError(f"SALAD needs more patches ({num_patches}) than clusters ({num_clusters})")
    dustbin = dustbin_score.float().expand(batch, 1, num_patches)
    augmented = torch.cat([scores, dustbin], dim=1)
    norm = -math.log(num_patches + num_clusters)
    log_a = torch.full((num_clusters + 1,), norm, device=scores.device)
    log_a = torch.cat([log_a[:-1], log_a[-1:] + math.log(num_patches - num_clusters)])
    log_b = torch.full((num_patches,), norm, device=scores.device)
    u = torch.zeros(batch, num_clusters + 1, device=scores.device)
    v = torch.zeros(batch, num_patches, device=scores.device)
    for _ in range(iterations):
        u = log_a - torch.logsumexp(augmented + v[:, None, :], dim=2)
        v = log_b - torch.logsumexp(augmented + u[:, :, None], dim=1)
    return augmented + u[:, :, None] + v[:, None, :] - norm


def mlp(config: SaladConfig, output_dim: int, dropout: bool) -> nn.Sequential:
    """Linear, (dropout,) ReLU, linear: the official per-token 1x1 convolutions, dropout before the ReLU."""
    middle = [nn.Dropout(config.dropout)] if dropout else []
    return nn.Sequential(
        nn.Linear(config.input_dim, config.hidden_dim), *middle, nn.ReLU(), nn.Linear(config.hidden_dim, output_dim)
    )


class SaladHead(nn.Module):
    def __init__(self, config: SaladConfig = PRESETS["medium"]) -> None:
        super().__init__()
        self.config = config
        self.local_features = mlp(config, config.cluster_dim, dropout=True)
        self.assignment_scores = mlp(config, config.num_clusters, dropout=True)
        self.global_features = mlp(config, config.token_dim, dropout=False)
        self.dustbin_score = nn.Parameter(torch.tensor(config.dustbin_initial_score))

    def describe(self, features) -> torch.Tensor:
        """Descriptors of EncoderFeatures; OnnxDescriptor has the same method."""
        return self(features.patch_tokens, features.class_token)

    def forward(self, patch_tokens: torch.Tensor, class_token: torch.Tensor) -> torch.Tensor:
        """(B, P, 768) patch tokens and (B, 768) class token -> (B, descriptor_dim) unit descriptors, fp32."""
        local = self.local_features(patch_tokens)  # (B, P, cluster_dim)
        scores = self.assignment_scores(patch_tokens)  # (B, P, num_clusters)
        token = self.global_features(class_token)  # (B, token_dim)
        with torch.autocast(patch_tokens.device.type, enabled=False):
            log_plan = log_sinkhorn(scores.float().transpose(1, 2), self.dustbin_score, self.config.sinkhorn_iterations)
            assignment = log_plan[:, :-1].exp()  # (B, num_clusters, P), dustbin dropped
            clusters = F.normalize(torch.bmm(assignment, local.float()), dim=2)  # (B, num_clusters, cluster_dim)
            descriptor = torch.cat([F.normalize(token.float(), dim=1), clusters.transpose(1, 2).flatten(1)], dim=1)
            return F.normalize(descriptor, dim=1)
