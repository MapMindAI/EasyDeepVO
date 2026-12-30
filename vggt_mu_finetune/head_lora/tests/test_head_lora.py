"""Adapters, loss and validation on a randomly initialized VGGT-μ, on the CPU (needs vggt-mu on PYTHONPATH)."""

import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vggtmu.train.data")
pytest.importorskip("tyro")

from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from vggtmu import VGGTMu
from vggtmu.train.data import Batch, DataConfig
from vggtmu.train.loss import LossConfig

from vggt_mu_finetune.dataset_create.convert_colmap_to_vggtmu import convert
from vggt_mu_finetune.dataset_create.tests.synthetic_scene import write_scene
from vggt_mu_finetune.head_lora.adapters import (
    add_adapters,
    adapter_state,
    head_linears,
    load_adapter_state,
    merged_state,
)
from vggt_mu_finetune.head_lora.compare_runs import summarize
from vggt_mu_finetune.head_lora.train import head_loss, mark_metric
from vggt_mu_finetune.head_lora.validation import load_validation_batches, validate

IMAGES = torch.rand(1, 4, 3, 32, 48, generator=torch.Generator().manual_seed(0))


def make_model(rank=8):
    torch.manual_seed(0)
    model = VGGTMu().eval()
    add_adapters(model, rank, 8.0)
    return model


def perturb(model):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".0.B"):
                parameter.normal_(std=0.01)


@torch.no_grad()
def outputs(model):
    return model(IMAGES, steps=2)


@pytest.mark.parametrize("rank", [8, 32])
def test_adapters_start_as_identity_on_the_two_heads(rank):
    torch.manual_seed(0)
    plain = VGGTMu().eval()
    model = make_model(rank)
    expected, actual = outputs(plain), outputs(model)
    assert all(torch.equal(expected[k], actual[k]) for k in expected)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) == 2 * len(head_linears(model)) == 2 * 24
    assert all(name.startswith(("camera_head.", "rel_head.")) for name in trainable)


def test_merged_weights_load_in_plain_model(tmp_path):
    model = make_model()
    perturb(model)
    torch.save(merged_state(model), tmp_path / "vggtmu.pt")
    expected, actual = outputs(model), outputs(VGGTMu.from_pretrained(str(tmp_path / "vggtmu.pt")))
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])
    assert len(adapter_state(model)) == 48  # merging leaves the model as it was


def test_checkpoint_restores_model_and_average():
    model = make_model()
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.5), use_buffers=True)
    average.update_parameters(model)
    perturb(model)
    average.update_parameters(model)

    restored = make_model()
    restored_average = AveragedModel(restored, multi_avg_fn=get_ema_multi_avg_fn(0.5), use_buffers=True)
    load_adapter_state(restored, adapter_state(model))
    load_adapter_state(restored_average, adapter_state(average))
    average.update_parameters(model)  # the update count is restored too: the first update would copy the model
    restored_average.update_parameters(restored)
    for a, b in ((model, restored), (average, restored_average)):
        assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    with pytest.raises(ValueError):
        load_adapter_state(VGGTMu(), adapter_state(model))


def batch_of(groups):
    count = len(groups)
    poses_w2c = torch.eye(4).repeat(1, count, 1, 1)
    poses_w2c[0, :, 0, 3] = torch.arange(count) * 2.0
    K = torch.tensor([[40.0, 0, 24], [0, 40.0, 16], [0, 0, 1]]).repeat(1, count, 1, 1)
    return Batch(IMAGES[:, :count], poses_w2c, K, torch.tensor([groups]), torch.tensor([False]))


def test_loss_reaches_only_the_adapters():
    model = make_model()
    perturb(model)
    batch = batch_of([0, 0, 0, 0])
    mark_metric(batch)
    total, terms = head_loss(model, batch, 2, LossConfig(cond_prob=0.0, close_deg=181.0))
    total.backward()
    assert terms["scale"] > 0
    for name, parameter in model.named_parameters():
        assert (parameter.grad is not None and parameter.grad.abs().sum() > 0) == parameter.requires_grad, name


def test_mixed_scenes_are_not_metric():
    batch = batch_of([0, 1, 0, 1])
    mark_metric(batch)
    assert not batch.metric.any()


def test_validation_repeats(tmp_path):
    write_scene(tmp_path / "scenes" / "scene", seed=0)
    assert convert([tmp_path / "scenes"], tmp_path / "dataset", 15, 1)[0]["status"] == "converted"
    batches = load_validation_batches(DataConfig(root=str(tmp_path / "dataset"), resolution=64, num_workers=0), 2)
    model = make_model()
    first, second = (validate(model, batches, LossConfig(), torch.device("cpu")) for _ in range(2))
    assert first == second
    metrics, predicted, truth = first
    assert 0 <= metrics["auc_3"] <= metrics["auc_30"] <= 1 and np.isfinite(metrics["pose_loss"])
    assert len(predicted) == len(truth) == 2


def test_compare_runs_sorts_by_best_auc(tmp_path):
    for name, values in (("a", (0.1, 0.3, 0.2)), ("b", (0.1, 0.2, 0.4))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(dict(name=name, rank=8, alpha=8.0, lr=1e-4)))
        with open(tmp_path / name / "validation.csv", "w", newline="") as f:
            csv.writer(f).writerows([("step", "auc_3"), *enumerate(values)])
    rows = summarize(tmp_path)
    assert [(row["name"], row["step"], row["auc_3"]) for row in rows] == [("b", 2, 0.4), ("a", 1, 0.3)]
    assert rows[0]["pretrained_auc_3"] == 0.1
