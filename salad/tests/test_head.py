import pytest
import torch

from salad.model.head import PRESETS, SaladConfig, SaladHead, log_sinkhorn

EXPECTED_DIMENSIONS = {"small": 1088, "medium": 2112, "large": 8448}


def tokens(batch: int = 3, patches: int = 224, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, patches, 768, generator=generator), torch.randn(batch, 768, generator=generator)


@pytest.mark.parametrize("name", list(PRESETS))
def test_descriptor_dimension_norm_and_finite(name):
    head = SaladHead(PRESETS[name]).eval()
    descriptor = head(*tokens())
    assert PRESETS[name].descriptor_dim == EXPECTED_DIMENSIONS[name]
    assert descriptor.shape == (3, EXPECTED_DIMENSIONS[name])
    assert torch.isfinite(descriptor).all()
    torch.testing.assert_close(descriptor.norm(dim=1), torch.ones(3))


@pytest.mark.parametrize("patches", [14 * 14, 16 * 14, 9 * 16])  # 224x224, 256x224, 144x256
def test_resolutions(patches):
    assert SaladHead().eval()(*tokens(2, patches)).shape == (2, 2112)


def test_too_few_patches():
    with pytest.raises(ValueError):
        SaladHead()(*tokens(1, 32))


def test_bmm_aggregation_matches_explicit_sum():
    head = SaladHead(SaladConfig(num_clusters=4, cluster_dim=8, token_dim=8)).eval()
    patch_tokens, class_token = tokens(2, 20)
    local = head.local_features(patch_tokens)
    scores = head.assignment_scores(patch_tokens).transpose(1, 2)
    assignment = log_sinkhorn(scores, head.dustbin_score, 3)[:, :-1].exp()
    explicit = torch.zeros(2, 8, 4)  # (B, cluster_dim, num_clusters), the official layout
    for b in range(2):
        for k in range(4):
            for p in range(20):
                explicit[b, :, k] += assignment[b, k, p] * local[b, p]
    explicit = torch.nn.functional.normalize(explicit, dim=1).flatten(1)
    token = torch.nn.functional.normalize(head.global_features(class_token), dim=1)
    expected = torch.nn.functional.normalize(torch.cat([token, explicit], dim=1), dim=1)
    torch.testing.assert_close(head(patch_tokens, class_token), expected, rtol=1e-5, atol=1e-6)


def test_gradients_reach_every_head_parameter():
    head = SaladHead(PRESETS["small"]).train()
    head(*tokens(4, 64)).pow(2).sum().backward()
    head(*tokens(4, 64))[:, :100].sum().backward()
    for name, parameter in head.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_mixed_precision_output_is_fp32_and_unit():
    head = SaladHead().eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        descriptor = head(*tokens(2))
    assert descriptor.dtype == torch.float32
    torch.testing.assert_close(descriptor.norm(dim=1), torch.ones(2))


@pytest.mark.parametrize("name", list(PRESETS))
def test_matches_official_salad(name, salad_reference):
    reference = salad_reference
    config = PRESETS[name]
    ours = SaladHead(config).eval()
    with torch.no_grad():
        ours.dustbin_score.fill_(0.7)
    official = reference.SALAD(768, config.num_clusters, config.cluster_dim, config.token_dim).eval()
    convolution_pairs = [(ours.local_features, official.cluster_features), (ours.assignment_scores, official.score)]
    with torch.no_grad():
        for mine, theirs in convolution_pairs:
            for i in (0, 3):
                theirs[i].weight.copy_(mine[i].weight[:, :, None, None])
                theirs[i].bias.copy_(mine[i].bias)
        for i in (0, 2):
            official.token_features[i].weight.copy_(ours.global_features[i].weight)
            official.token_features[i].bias.copy_(ours.global_features[i].bias)
        official.dust_bin.copy_(ours.dustbin_score)
    patch_tokens, class_token = tokens(2, 16 * 14)
    feature_map = patch_tokens.transpose(1, 2).reshape(2, 768, 16, 14)
    torch.testing.assert_close(
        ours(patch_tokens, class_token), official((feature_map, class_token)), rtol=1e-4, atol=1e-6
    )
