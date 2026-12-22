from pathlib import Path

import pytest
import torch

vggtmu = pytest.importorskip("vggtmu")

from salad.model.encoder import SharedEncoder, encoder_identifier  # noqa: E402
from salad.model.head import SaladConfig, SaladHead  # noqa: E402
from salad.model.checkpoint import load_vggtmu  # noqa: E402


@pytest.fixture(scope="module")
def random_vggtmu():
    torch.manual_seed(0)
    return vggtmu.VGGTMu().eval()


def images(batch: int, height: int, width: int) -> torch.Tensor:
    return torch.rand(batch, 3, height, width, generator=torch.Generator().manual_seed(2))


def assert_matches_encode(model: torch.nn.Module, batch: torch.Tensor) -> None:
    encoder = SharedEncoder(model)
    features = encoder.features(batch)
    expected_tokens, expected_class = model.encode(batch[None], cls=True)
    assert features.patch_tokens.shape == (len(batch), (batch.shape[2] // 16) * (batch.shape[3] // 16), 768)
    assert torch.equal(encoder.pose_tokens(features.patch_tokens), expected_tokens[0])
    assert torch.equal(features.class_token, expected_class[0])


def test_shared_path_matches_encode(random_vggtmu):
    assert_matches_encode(random_vggtmu, images(2, 64, 48))


def test_frozen_encoder_gets_no_gradients_and_stays_in_eval(random_vggtmu):
    head = SaladHead(SaladConfig(num_clusters=4, cluster_dim=8, token_dim=8))
    encoder = SharedEncoder(random_vggtmu)
    parent = torch.nn.ModuleList([encoder, head]).train()
    assert parent.training and head.training and not any(m.training for m in random_vggtmu.modules())
    features = encoder.features(images(4, 64, 48))
    head(features.patch_tokens, features.class_token).sum().backward()
    assert all(p.grad is None and not p.requires_grad for p in random_vggtmu.parameters())
    assert all(p.grad is not None for p in head.parameters())


def test_encoder_identifier_tracks_weights(random_vggtmu):
    identifier = encoder_identifier(random_vggtmu)
    assert identifier.startswith("vggtmu:") and identifier == encoder_identifier(random_vggtmu)
    other = vggtmu.VGGTMu()
    assert encoder_identifier(other) != identifier


@pytest.mark.skipif(
    not (Path(torch.hub.get_dir()) / "checkpoints" / "vggtmu-v1.0.pt").exists(),
    reason="released VGGT-μ weights not in the torch hub cache",
)
@pytest.mark.parametrize("height, width", [(256, 224), (224, 224), (144, 256)])
def test_released_weights_shared_path_matches_encode(height, width):
    assert_matches_encode(load_vggtmu(), images(2, height, width))
