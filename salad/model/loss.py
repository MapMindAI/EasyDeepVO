"""Official SALAD loss: multi-similarity loss on dot products of the pairs a multi-similarity miner picks."""

import torch
from pytorch_metric_learning import losses, miners
from pytorch_metric_learning.distances import CosineSimilarity, DotProductSimilarity

from ..config import TrainConfig


class MetricLoss:
    def __init__(self, config: TrainConfig) -> None:
        self.loss = losses.MultiSimilarityLoss(
            alpha=config.loss_alpha, beta=config.loss_beta, base=config.loss_base, distance=DotProductSimilarity()
        )
        self.miner = miners.MultiSimilarityMiner(epsilon=config.miner_epsilon, distance=CosineSimilarity())

    def __call__(self, descriptors: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, tuple]:
        """The loss in fp32 and the mined pairs (anchor, positive, anchor, negative indices)."""
        with torch.autocast(descriptors.device.type, enabled=False):
            descriptors = descriptors.float()
            pairs = self.miner(descriptors, labels)
            return self.loss(descriptors, labels, pairs), pairs


def pair_statistics(descriptors: torch.Tensor, pairs: tuple) -> dict[str, float]:
    """Mean similarity and count of the mined positive and negative pairs, and the share of anchors in them."""
    anchor_positive, positive, anchor_negative, negative = pairs
    similarity = descriptors.detach().float() @ descriptors.detach().float().T

    def mean(first: torch.Tensor, second: torch.Tensor) -> float:
        return similarity[first, second].mean().item() if len(first) else float("nan")

    return {
        "positive_similarity": mean(anchor_positive, positive),
        "negative_similarity": mean(anchor_negative, negative),
        "mined_positive_pairs": len(anchor_positive),
        "mined_negative_pairs": len(anchor_negative),
        "mined_anchor_fraction": len(torch.cat([anchor_positive, anchor_negative]).unique()) / len(descriptors),
    }
