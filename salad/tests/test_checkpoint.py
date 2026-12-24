from dataclasses import asdict

import pytest
import torch

from salad.config import TrainConfig
from salad.model.head import PRESETS, SaladHead
from salad.model.checkpoint import CHECKPOINT_FORMAT, load_head

pytest.importorskip("pytorch_metric_learning")  # train.py imports loss.py
from salad.train import restore_rng_states, rng_states, save_checkpoint  # noqa: E402


def test_saved_head_reproduces_descriptors(tmp_path):
    config = TrainConfig(model="small")
    head = SaladHead(config.head_config)
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.add_(0.01 * torch.randn_like(parameter))
    head.eval()
    patch_tokens, class_token = torch.randn(3, 224, 768), torch.randn(3, 768)
    expected = head(patch_tokens, class_token)
    state = {
        "format": CHECKPOINT_FORMAT,
        "head": head.state_dict(),
        "head_config": asdict(config.head_config),
        "train_config": asdict(config),
        "epoch": 2,
        "global_step": 10,
        "best_r1": 50.0,
        "encoder_id": "vggtmu-v1.0.pt:0",
        "split_id": "gsv:1000:42:0",
        "rng": rng_states(),
    }
    save_checkpoint(tmp_path / "last.pt", state)
    loaded, info = load_head(tmp_path / "last.pt")
    assert not loaded.training and loaded.config == PRESETS["small"]
    assert info["split_id"] == state["split_id"] and info["train_config"] == asdict(config)
    torch.testing.assert_close(loaded(patch_tokens, class_token), expected, rtol=0, atol=0)
    assert not any(
        "model." in key or "encoder" in key for key in torch.load(tmp_path / "last.pt", weights_only=False)["head"]
    )


def test_rng_states_round_trip():
    states = rng_states()
    first = torch.rand(3)
    restore_rng_states(states)
    assert torch.equal(torch.rand(3), first)


def test_rejects_other_files(tmp_path):
    torch.save({"head": {}}, tmp_path / "other.pt")
    with pytest.raises(ValueError):
        load_head(tmp_path / "other.pt")
