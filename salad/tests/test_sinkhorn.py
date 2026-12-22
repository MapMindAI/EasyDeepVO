import math

import pytest
import torch

from salad.model.head import log_sinkhorn


def scores(batch: int = 2, clusters: int = 8, patches: int = 50) -> torch.Tensor:
    return 3 * torch.randn(batch, clusters, patches, generator=torch.Generator().manual_seed(1))


def test_plan_is_finite_and_non_negative():
    plan = log_sinkhorn(scores(), torch.tensor(1.0), 3).exp()
    assert torch.isfinite(plan).all() and (plan >= 0).all()


def test_extreme_scores_stay_finite():
    plan = log_sinkhorn(1e4 * scores(), torch.tensor(1.0), 3).exp()
    assert torch.isfinite(plan).all()


def test_marginals_converge():
    clusters, patches = 8, 50
    plan = log_sinkhorn(scores(clusters=clusters, patches=patches), torch.tensor(1.0), 200).exp()
    cluster_mass = torch.ones(clusters + 1)
    cluster_mass[-1] = patches - clusters
    torch.testing.assert_close(plan.sum(2), cluster_mass.expand(2, -1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(plan.sum(1), torch.ones(2, patches), rtol=1e-4, atol=1e-4)


def test_more_iterations_reduce_marginal_error():
    def row_error(iterations: int) -> float:
        plan = log_sinkhorn(scores(), torch.tensor(1.0), iterations).exp()
        target = torch.ones(9)
        target[-1] = 42
        return (plan.sum(2) - target).abs().max().item()

    assert row_error(20) < row_error(3) < row_error(1)


def test_patches_must_outnumber_clusters():
    with pytest.raises(ValueError):
        log_sinkhorn(scores(clusters=16, patches=16), torch.tensor(1.0), 3)


def test_matches_official_three_iterations(salad_reference):
    s = scores()
    expected = salad_reference.get_matching_probs(s, torch.tensor(1.0), 3)
    torch.testing.assert_close(log_sinkhorn(s, torch.tensor(1.0), 3), expected, rtol=1e-5, atol=1e-5)
    assert not math.isnan(expected.sum().item())
