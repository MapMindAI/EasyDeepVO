import json
import shutil

import numpy as np
import pytest

from vggt_mu_finetune.dataset_create.convert_colmap_to_vggtmu import convert, covisibility_pairs, find_scenes
from vggt_mu_finetune.dataset_create.tests.synthetic_scene import PINHOLE_CAMERAS, write_scene
from vggt_mu_finetune.dataset_create.validate_vggtmu_dataset import validate
from vggt_mu_finetune.dataset_create.vggtmu_dataset import load_registry, pair_statistics

DISTORTED_CAMERAS = {**PINHOLE_CAMERAS, 9: ("SIMPLE_RADIAL", 96, 72, [80.0, 48.0, 36.0, 0.0])}


def run(inputs, dataset, **options):
    return convert(inputs, dataset, min_shared_points=15, workers=1, **options)


def entry_of(dataset, source):
    (entry,) = [entry for entry in load_registry(dataset).values() if entry["source_path"] == str(source)]
    return entry


def load_info(dataset, entry):
    return np.load(dataset / entry["metadata_file"], allow_pickle=True).item()


def files_below(folder):
    return {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}


@pytest.mark.parametrize("text", [False, True])
def test_metadata_matches_the_model(tmp_path, text):
    source = tmp_path / "data/scene"
    poses_w2c = write_scene(source, text=text)
    before = files_below(source)
    (entry,) = run([tmp_path / "data"], tmp_path / "out")
    assert files_below(source) == before
    assert entry["status"] == "converted", entry["reason"]
    assert entry["camera_models"] == ["PINHOLE", "SIMPLE_PINHOLE"]

    info = load_info(tmp_path / "out", entry)
    subfolder = "sub_folder" if text else "sub folder"
    assert info["image_paths"].tolist() == [str(source / f"images/{subfolder}/{i:03d}.png") for i in range(30)]
    np.testing.assert_allclose(info["poses"], poses_w2c, atol=1e-12)
    np.testing.assert_array_equal(info["intrinsics"][0], [[80, 0, 47], [0, 82, 35], [0, 0, 1]])
    np.testing.assert_array_equal(info["intrinsics"][1], [[90, 0, 36.5], [0, 90, 48.5], [0, 0, 1]])
    # Lag k shares 100 - 10 k of 100 distinct points; fewer than 15 are dropped.
    expected = {(i, j): 1 - (j - i) / 10 for i in range(30) for j in range(i + 1, min(i + 9, 30))}
    assert dict(zip(map(tuple, info["pairs"].tolist()), info["overlaps"].tolist())) == pytest.approx(expected)
    assert not [path for path in (tmp_path / "out").rglob("*") if path.suffix not in ("", ".npy", ".json")]


def test_covisibility_matches_brute_force(monkeypatch):
    monkeypatch.setattr("vggt_mu_finetune.dataset_create.convert_colmap_to_vggtmu.COVISIBILITY_BLOCK", 7)
    rng = np.random.default_rng(0)
    points = [rng.integers(0, 400, rng.integers(0, 150)) for _ in range(40)]
    pairs, overlaps = covisibility_pairs(points, 3)
    expected = {}
    for i in range(40):
        for j in range(i + 1, 40):
            first, second = set(points[i].tolist()), set(points[j].tolist())
            if len(first & second) >= 3:
                expected[i, j] = len(first & second) / min(len(first), len(second))
    assert list(map(tuple, pairs.tolist())) == sorted(expected)
    np.testing.assert_allclose(overlaps, [expected[pair] for pair in sorted(expected)], rtol=1e-6)


def test_perfect_overlap_is_kept_but_reported():
    pairs, overlaps = covisibility_pairs([np.arange(50), np.arange(20), np.arange(40, 90)], 5)
    assert dict(zip(map(tuple, pairs.tolist()), overlaps.tolist())) == pytest.approx({(0, 1): 1.0, (0, 2): 0.2})
    statistics = pair_statistics(3, pairs, overlaps)
    assert statistics["perfect_overlap_pairs"] == 1
    assert [graph["num_pairs"] for graph in statistics["graphs"]] == [1, 0]


def test_distorted_scene_is_skipped_then_retried(tmp_path):
    bad, good, dataset = tmp_path / "data/bad", tmp_path / "data/good", tmp_path / "out"
    write_scene(bad, cameras=DISTORTED_CAMERAS)
    write_scene(good)
    run([tmp_path / "data"], dataset)
    entry = entry_of(dataset, bad)
    assert entry["status"] == "skipped_distortion"
    assert entry["unsupported_cameras"] == [{"camera_id": 9, "model": "SIMPLE_RADIAL"}]
    assert entry["metadata_file"] is None
    assert entry_of(dataset, good)["status"] == "converted"
    assert len(list((dataset / "prep_scene_info").iterdir())) == 1
    summary = json.loads((dataset / "dataset_summary.json").read_text())
    assert summary["unsupported_cameras"] == [{"source_path": str(bad), "camera_models": ["SIMPLE_RADIAL"]}]

    shutil.rmtree(bad)
    write_scene(bad)
    assert run([tmp_path / "data"], dataset) == []
    (retried,) = run([tmp_path / "data"], dataset, retry=True)
    assert retried["status"] == "converted" and retried["scene_id"] == entry["scene_id"]
    assert "unsupported_cameras" not in entry_of(dataset, bad)
    assert not validate(dataset, workers=1)["validation"]["errors"]


def test_unused_distorted_camera_is_ignored(tmp_path):
    write_scene(tmp_path / "scene", text=True)
    with open(tmp_path / "scene/sparse/0/cameras.txt", "a") as file:
        file.write("11 OPENCV 96 72 80 80 48 36 0 0 0 0\n")
    assert run([tmp_path / "scene"], tmp_path / "out")[0]["status"] == "converted"


def test_append_same_folder_name_and_duplicates(tmp_path):
    dataset = tmp_path / "out"
    first, second = tmp_path / "a/scene", tmp_path / "elsewhere/b/scene"
    write_scene(first, seed=1)
    write_scene(second, seed=2)
    (entry,) = run([tmp_path / "a"], dataset)
    content = (dataset / entry["metadata_file"]).read_bytes()

    run([tmp_path / "elsewhere"], dataset)
    # The same scenes through a symlink, a repeated input and the scene folder itself.
    (tmp_path / "link").symlink_to(tmp_path / "a")
    assert run([tmp_path / "link", tmp_path / "a", first, second], dataset) == []
    assert len(load_registry(dataset)) == 2 == len(list((dataset / "prep_scene_info").iterdir()))
    assert (dataset / entry["metadata_file"]).read_bytes() == content
    summary = validate(dataset, workers=1)
    assert not summary["validation"]["errors"]
    assert summary["converted_scenes"] == 2 and summary["registered_images"] == 60

    # Reproducible, also with several workers.
    run([tmp_path / "a", tmp_path / "elsewhere"], tmp_path / "again")
    convert([tmp_path / "a", tmp_path / "elsewhere"], tmp_path / "parallel", 15, workers=2)
    for other in ("again", "parallel"):
        assert (tmp_path / other / entry["metadata_file"]).read_bytes() == content


def test_failures_keep_existing_metadata(tmp_path):
    dataset, good, broken = tmp_path / "out", tmp_path / "good", tmp_path / "broken"
    write_scene(good)
    (entry,) = run([good], dataset)
    content = (dataset / entry["metadata_file"]).read_bytes()
    write_scene(broken)
    (broken / "sparse/0/images.bin").write_bytes(b"\x01")
    write_scene(tmp_path / "incomplete")
    (tmp_path / "incomplete/sparse/0/points3D.bin").unlink()
    statuses = [entry["status"] for entry in run([broken, tmp_path / "incomplete"], dataset)]
    assert statuses == ["failed", "failed"]
    assert entry_of(dataset, broken)["reason"]
    assert len(list((dataset / "prep_scene_info").iterdir())) == 1

    # A rebuild that fails keeps the scene; one that works replaces it.
    (good / "images/sub folder/003.png").rename(tmp_path / "moved.png")
    assert run([good], dataset, rebuild=True)[0]["status"] == "failed"
    kept = entry_of(dataset, good)
    assert kept["status"] == "converted" and kept["failed_rebuild"]["status"] == "failed"
    assert (dataset / entry["metadata_file"]).read_bytes() == content
    (tmp_path / "moved.png").rename(good / "images/sub folder/003.png")
    run([good], dataset, rebuild=True)
    assert "failed_rebuild" not in entry_of(dataset, good)


def test_image_size_must_match_camera(tmp_path):
    write_scene(tmp_path / "scene")
    shutil.copy(tmp_path / "scene/images/sub folder/000.png", tmp_path / "scene/images/sub folder/001.png")
    (entry,) = run([tmp_path / "scene"], tmp_path / "out")
    assert entry["status"] == "failed" and "size" in entry["reason"]


def test_validation_finds_missing_and_broken_images(tmp_path):
    dataset, source = tmp_path / "out", tmp_path / "scene"
    write_scene(source)
    (entry,) = run([source], dataset)
    missing, broken = source / "images/sub folder/004.png", source / "images/sub folder/006.png"
    missing.unlink()
    broken.write_bytes(broken.read_bytes()[:2000])
    summary = validate(dataset, workers=1)
    assert summary["missing_images"] == {entry["scene_id"]: [str(missing), str(broken)]}
    assert "2 images missing or undecodable" in summary["validation"]["errors"][entry["scene_id"]][0]


def test_validation_finds_altered_and_unregistered_metadata(tmp_path):
    dataset = tmp_path / "out"
    write_scene(tmp_path / "scene")
    (entry,) = run([tmp_path / "scene"], dataset)
    info = load_info(dataset, entry)
    info["pairs"][0] = [0, 99]
    info["poses"][3, :3, :3] *= 2
    np.save(dataset / entry["metadata_file"], info)
    shutil.copy(dataset / entry["metadata_file"], dataset / "prep_scene_info/stray.npy")
    errors = validate(dataset, workers=1)["validation"]["errors"]
    text = " ".join(errors[entry["scene_id"]])
    assert "changed since" in text and "out of range" in text and "1 invalid poses" in text
    assert "stray" in errors


def test_find_scenes_survives_link_cycles(tmp_path):
    write_scene(tmp_path / "group/scene", num_images=2)
    (tmp_path / "group/loop").symlink_to(tmp_path)
    assert find_scenes(tmp_path) == [tmp_path / "group/scene"]
