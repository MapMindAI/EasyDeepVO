import struct

import numpy as np

from salad.dataset import load_place_manifest
from salad.prepare_colmap import (
    _read_images_binary,
    _read_images_text,
    covisibility_places,
    find_scenes,
    scene_places,
)
from salad.prepare_retrieval import write_places_manifest

# Two groups of five images, each group seeing its own points; "c" sees too few of group a's points.
OBSERVED = {
    **{f"a/{number}.jpg": np.arange(100) for number in range(5)},
    **{f"b/{number}.jpg": np.arange(100, 180) for number in range(5)},
    "c/0.jpg": np.arange(95, 100),
}


def _write_binary(path, observed):
    data = struct.pack("<Q", len(observed))
    for image_id, (name, points) in enumerate(observed.items()):
        data += struct.pack("<i7di", image_id, 1, 0, 0, 0, 0, 0, 0, 1) + name.encode() + b"\0"
        ids = np.concatenate([points, [-1]])
        data += struct.pack("<Q", len(ids))
        data += b"".join(struct.pack("<ddq", 1.0, 2.0, point) for point in ids)
    path.write_bytes(data)


def _write_text(path, observed):
    lines = ["# comment"]
    for image_id, (name, points) in enumerate(observed.items()):
        lines.append(f"{image_id} 1 0 0 0 0 0 0 1 {name}")
        lines.append(" ".join(f"1.0 2.0 {point}" for point in [*points, -1]))
    path.write_text("\n".join(lines) + "\n")


def test_readers_match(tmp_path):
    _write_binary(tmp_path / "images.bin", OBSERVED)
    _write_text(tmp_path / "images.txt", OBSERVED)
    for images in (_read_images_binary(tmp_path / "images.bin"), _read_images_text(tmp_path / "images.txt")):
        assert images.keys() == OBSERVED.keys()
        for name, points in OBSERVED.items():
            np.testing.assert_array_equal(images[name], points)


def test_covisibility_places():
    places = covisibility_places(OBSERVED)
    assert sorted(places) == [[f"a/{number}.jpg" for number in range(5)], [f"b/{number}.jpg" for number in range(5)]]


def test_scenes_to_manifest(tmp_path):
    data_root = tmp_path / "data"
    for scene, model in (("group/one", "sparse/0"), ("two", "sparse")):
        (data_root / scene / model).mkdir(parents=True)
        _write_binary(data_root / scene / model / "images.bin", OBSERVED)
        for name in OBSERVED:
            (data_root / scene / "images" / name).parent.mkdir(parents=True, exist_ok=True)
            (data_root / scene / "images" / name).touch()
    (data_root / "no_images" / "sparse" / "0").mkdir(parents=True)
    _write_binary(data_root / "no_images" / "sparse" / "0" / "images.bin", OBSERVED)

    scenes = find_scenes(data_root)
    assert [scene.relative_to(data_root).as_posix() for scene, _ in scenes] == ["group/one", "two"]
    places = [place for scene, model in scenes for place in scene_places(data_root, scene, model, ["b"])]
    assert [place["key"] for place in places] == ["group/one:000000", "two:000000"]
    assert places[0]["images"][0] == "group/one/images/a/0.jpg"

    index = load_place_manifest(write_places_manifest(tmp_path / "output", data_root, places))
    assert index.num_places == 2
