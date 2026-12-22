import struct

import numpy as np

from salad.dataset.places import load_place_manifest
from salad.dataset.prepare_colmap import (
    RegisteredImage,
    _read_images_binary,
    _read_images_text,
    covisibility_places,
    drop_duplicate_scenes,
    find_scenes,
    scene_places,
)
from salad.dataset.prepare_retrieval import write_places_manifest

# Two groups of five images, each group seeing its own points; "c" sees too few of group a's points.
OBSERVED = {
    **{f"a/{number}.jpg": np.arange(100) for number in range(5)},
    **{f"b/{number}.jpg": np.arange(100, 180) for number in range(5)},
    "c/0.jpg": np.arange(95, 100),
}
# Cameras one unit apart along x, each frame turned TURN_DEGREES more than the last, so all are distinct views.
CENTER_X = {name: float(name[2]) for name in OBSERVED}
TURN_DEGREES = 40.0


def _rotation_y(degrees):
    """Quaternion (w, x, y, z) and matrix of a world-to-camera rotation about y."""
    radians = np.radians(degrees)
    matrix = np.array([[np.cos(radians), 0, np.sin(radians)], [0, 1, 0], [-np.sin(radians), 0, np.cos(radians)]])
    return [np.cos(radians / 2), 0.0, np.sin(radians / 2), 0.0], matrix


def _images(turn_degrees):
    images = {}
    for name, points in OBSERVED.items():
        radians = np.radians(turn_degrees * CENTER_X[name])
        direction = np.array([np.sin(radians), 0.0, np.cos(radians)])
        images[name] = RegisteredImage(points, np.array([CENTER_X[name], 0.0, 0.0]), direction)
    return images


def _write_binary(path, observed):
    data = struct.pack("<Q", len(observed))
    for image_id, (name, points) in enumerate(observed.items()):
        data += (
            struct.pack("<i7di", image_id, *_rotation_y(TURN_DEGREES * CENTER_X[name])[0], CENTER_X[name], 2, 3, 1)
            + name.encode()
            + b"\0"
        )
        ids = np.concatenate([points, [-1]])
        data += struct.pack("<Q", len(ids))
        data += b"".join(struct.pack("<ddq", 1.0, 2.0, point) for point in ids)
    path.write_bytes(data)


def _write_text(path, observed):
    lines = ["# comment"]
    for image_id, (name, points) in enumerate(observed.items()):
        pose = " ".join(str(value) for value in [*_rotation_y(TURN_DEGREES * CENTER_X[name])[0], CENTER_X[name], 2, 3])
        lines.append(f"{image_id} {pose} 1 {name}")
        lines.append(" ".join(f"1.0 2.0 {point}" for point in [*points, -1]))
    path.write_text("\n".join(lines) + "\n")


def test_readers_match(tmp_path):
    _write_binary(tmp_path / "images.bin", OBSERVED)
    _write_text(tmp_path / "images.txt", OBSERVED)
    for images in (_read_images_binary(tmp_path / "images.bin"), _read_images_text(tmp_path / "images.txt")):
        assert images.keys() == OBSERVED.keys()
        for name, points in OBSERVED.items():
            np.testing.assert_array_equal(images[name].points, points)
            rotation_w2c = _rotation_y(TURN_DEGREES * CENTER_X[name])[1]
            np.testing.assert_allclose(images[name].center, -rotation_w2c.T @ [CENTER_X[name], 2, 3], atol=1e-9)
            np.testing.assert_allclose(images[name].direction, rotation_w2c[2], atol=1e-9)


def test_covisibility_places():
    places = covisibility_places(_images(TURN_DEGREES))
    assert sorted(places) == [[f"a/{number}.jpg" for number in range(5)], [f"b/{number}.jpg" for number in range(5)]]


def test_close_images_are_skipped():
    # Same direction, one-step spacing below the three-step minimum: frames 0 and 3 only, too few for a place.
    assert covisibility_places(_images(turn_degrees=0.0)) == []
    assert covisibility_places(_images(turn_degrees=20.0)) == []


def test_scenes_to_manifest(tmp_path):
    data_root = tmp_path / "data"
    # "copy" holds the same image bytes as "group/one" (the same capture processed twice); "other" its own.
    for scene, model in (("group/one", "sparse/0"), ("copy", "sparse"), ("other", "sparse/0")):
        (data_root / scene / model).mkdir(parents=True)
        _write_binary(data_root / scene / model / "images.bin", OBSERVED)
        for name in OBSERVED:
            (data_root / scene / "images" / name).parent.mkdir(parents=True, exist_ok=True)
            content = name if scene != "other" else f"other {name}"
            (data_root / scene / "images" / name).write_text(content)
    (data_root / "no_images" / "sparse" / "0").mkdir(parents=True)
    _write_binary(data_root / "no_images" / "sparse" / "0" / "images.bin", OBSERVED)

    scenes = find_scenes(data_root)
    assert [scene.relative_to(data_root).as_posix() for scene, _ in scenes] == ["copy", "group/one", "other"]
    results = {
        scene.relative_to(data_root).as_posix(): scene_places(data_root, scene, model, ["b"]) for scene, model in scenes
    }
    assert len(results["group/one"][1]) == 5
    places = drop_duplicate_scenes(results)
    assert [place["key"] for place in places] == ["copy:000000", "other:000000"]
    assert places[0]["images"][0] == "copy/images/a/0.jpg"

    index = load_place_manifest(write_places_manifest(tmp_path / "output", data_root, places))
    assert index.num_places == 2
