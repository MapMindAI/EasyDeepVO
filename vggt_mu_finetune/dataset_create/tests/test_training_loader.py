"""The original VGGT-μ loader and target code on converted scenes (needs vggt-mu on PYTHONPATH and torchvision)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
data = pytest.importorskip("vggtmu.train.data")
training_loss = pytest.importorskip("vggtmu.train.loss")
geometry = pytest.importorskip("vggtmu.geometry")

from vggt_mu_finetune.dataset_create.convert_colmap_to_vggtmu import convert
from vggt_mu_finetune.dataset_create.tests.synthetic_scene import write_scene

BATCH = 2


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    """(dataset folder, poses of both scenes): two scenes of the same name appended from different folders."""
    root = tmp_path_factory.mktemp("loader")
    poses = []
    for seed, folder in enumerate(("a", "b")):
        poses.append(write_scene(root / folder / "scene", seed=seed, text=bool(seed)))
        assert convert([root / folder], root / "out", 15, 1)[0]["status"] == "converted"
    return root / "out", np.stack(poses)


def batches(dataset, length, count, mix_prob=0.0, num_workers=0):
    config = data.DataConfig(
        root=str(dataset),
        seq_len=(length, length),
        frames_per_gpu=BATCH * length,
        resolution=64,
        mix_prob=mix_prob,
        num_workers=num_workers,
    )
    loader, _ = data.loader(config, rank=0, world_size=1, seed=0)
    return [batch for _, batch in zip(range(count), loader)]


def scene_and_frames(poses_w2c, all_poses):
    """Which scene and which of its frames each pose is."""
    distance = np.abs(all_poses[None] - poses_w2c[:, None, None].astype(np.float64)).max(axis=(-1, -2))
    flat = distance.reshape(len(poses_w2c), -1)
    assert (flat.min(axis=1) < 1e-5).all()
    return np.unravel_index(flat.argmin(axis=1), distance.shape[1:])


@pytest.mark.parametrize("length", [2, 4, 8, 16, 24])
def test_batches_and_relative_targets(converted, length):
    dataset, all_poses = converted
    for batch in batches(dataset, length, 2):
        height, width = batch.images.shape[-2:]
        assert batch.images.shape == (BATCH, length, 3, height, width) and max(height, width) == 64
        assert batch.poses.shape == (BATCH, length, 4, 4)
        assert batch.K.shape == (BATCH, length, 3, 3)
        assert batch.group.shape == (BATCH, length)
        assert batch.metric.shape == (BATCH,)
        assert all(torch.isfinite(t).all() for t in (batch.images, batch.poses, batch.K))
        assert -1e-5 <= batch.images.min() and batch.images.max() <= 1 + 1e-5  # the blur rounds

        targets = geometry.relative_encoding(
            training_loss.target_encoding(batch, geometry.trajectory_scale(batch.poses))
        )
        assert targets.shape == (BATCH, length, length, 9)
        relative = geometry.encoding_to_hmat(targets).double().numpy()
        for b in range(BATCH):
            scenes, frames = scene_and_frames(batch.poses[b].numpy(), all_poses)
            assert len(set(scenes)) == 1 and len(set(frames)) == length
            source = all_poses[scenes, frames]
            inverse = np.linalg.inv(source)
            scale = np.linalg.norm(inverse[:, :3, 3] - inverse[0, :3, 3], axis=1).mean()
            expected = source[None] @ inverse[:, None]  # [i, j] maps camera i to camera j
            expected[..., :3, 3] /= scale
            np.testing.assert_allclose(relative[b], expected, atol=1e-4)
        conditioning = training_loss.sample_conditioning(batch, training_loss.LossConfig())
        assert torch.isfinite(conditioning.scale).all()


def test_sequences_come_from_every_scene(converted):
    dataset, all_poses = converted
    seen = set()
    for batch in batches(dataset, 2, 20, num_workers=2):
        for poses in batch.poses:
            seen.update(scene_and_frames(poses.numpy(), all_poses)[0].tolist())
    assert seen == {0, 1}


def test_mixed_sequences(converted):
    dataset, _ = converted
    for batch in batches(dataset, 8, 3, mix_prob=1.0):
        assert (batch.group.amax(1) > 0).all()
        target = training_loss.target_encoding(batch, geometry.trajectory_scale(batch.poses))
        assert torch.isfinite(geometry.relative_encoding(target)).all()
