import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("pytorch_metric_learning")

from pytorch_metric_learning import losses, miners  # noqa: E402
from pytorch_metric_learning.distances import CosineSimilarity, DotProductSimilarity  # noqa: E402

from salad.config import TrainConfig  # noqa: E402
from salad.model.loss import MetricLoss, pair_statistics  # noqa: E402


def default_loss() -> MetricLoss:
    config = TrainConfig()
    return MetricLoss(config.loss_alpha, config.loss_beta, config.loss_base, config.miner_epsilon)


def batch(noise: float, places: int = 60, per_place: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    centres = F.normalize(torch.randn(places, 64, generator=generator), dim=1)
    labels = torch.arange(places).repeat_interleave(per_place)
    descriptors = F.normalize(centres[labels] + noise * torch.randn(len(labels), 64, generator=generator), dim=1)
    return descriptors, labels


def test_matches_official_salad_loss_and_miner():
    descriptors, labels = batch(1.0)
    loss, pairs = default_loss()(descriptors, labels)
    statistics = pair_statistics(descriptors, pairs)
    miner = miners.MultiSimilarityMiner(epsilon=0.1, distance=CosineSimilarity())
    official = losses.MultiSimilarityLoss(alpha=1.0, beta=50, base=0.0, distance=DotProductSimilarity())
    torch.testing.assert_close(loss, official(descriptors, labels, miner(descriptors, labels)))
    assert torch.isfinite(loss) and statistics["mined_positive_pairs"] > 0 and statistics["mined_negative_pairs"] > 0
    assert all(-1 <= statistics[name] <= 1 for name in ("positive_similarity", "negative_similarity"))


def test_separated_places_cost_less():
    metric_loss = default_loss()
    assert metric_loss(*batch(0.1))[0] < metric_loss(*batch(2.0))[0]


def test_loss_is_fp32_under_autocast_and_backpropagates():
    descriptors, labels = batch(1.0)
    descriptors = descriptors.bfloat16().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _ = default_loss()(descriptors, labels)
    assert loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(descriptors.grad.float()).all()
