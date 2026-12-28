"""Synthetic COLMAP scenes, written without pycolmap so that the tests also check how the converter reads them."""

import struct

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

MODEL_IDS = {"SIMPLE_PINHOLE": 0, "PINHOLE": 1, "SIMPLE_RADIAL": 2, "OPENCV": 4}
# Two cameras of different size, used by the even and the odd images.
PINHOLE_CAMERAS = {
    3: ("PINHOLE", 96, 72, [80.0, 82.0, 47.0, 35.0]),
    7: ("SIMPLE_PINHOLE", 72, 96, [90.0, 36.5, 48.5]),
}
POINTS_PER_IMAGE = 100
POINT_STEP = 10  # image i sees points [10 i, 10 i + 100): overlap 1 - lag / 10
FIRST_IMAGE_ID = 5
IMAGE_ID_STEP = 3


def image_id(index):
    return FIRST_IMAGE_ID + IMAGE_ID_STEP * index


def scene_poses(num_images, seed):
    """Quaternions (w, x, y, z), translations and the 4x4 world-to-camera matrices."""
    rng = np.random.default_rng(seed)
    rotations = Rotation.from_rotvec(rng.normal(scale=0.4, size=(num_images, 3)))
    translations = rng.normal(scale=3.0, size=(num_images, 3))
    poses_w2c = np.tile(np.eye(4), (num_images, 1, 1))
    poses_w2c[:, :3, :3], poses_w2c[:, :3, 3] = rotations.as_matrix(), translations
    return rotations.as_quat()[:, [3, 0, 1, 2]], translations, poses_w2c


def write_scene(folder, num_images=30, seed=0, cameras=PINHOLE_CAMERAS, text=False):
    """A scene in folder; returns its world-to-camera poses in image id order."""
    model = folder / "sparse/0"
    model.mkdir(parents=True, exist_ok=True)
    camera_ids = [list(cameras)[index % len(cameras)] for index in range(num_images)]
    quaternions, translations, poses_w2c = scene_poses(num_images, seed)
    rng = np.random.default_rng(seed)
    subfolder = "sub_folder" if text else "sub folder"  # COLMAP's text format cannot hold spaces
    names = [f"{subfolder}/{index:03d}.png" for index in range(num_images)]
    (folder / "images" / subfolder).mkdir(parents=True, exist_ok=True)
    for name, camera_id in zip(names, camera_ids):
        _, width, height, _ = cameras[camera_id]
        Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8)).save(folder / "images" / name)
    # The last two observations: a repeated 3D point and a keypoint without one.
    observations = [
        [*range(index * POINT_STEP, index * POINT_STEP + POINTS_PER_IMAGE), index * POINT_STEP, -1]
        for index in range(num_images)
    ]
    tracks = {}
    for index, points in enumerate(observations):
        for position, point in enumerate(points):
            if point >= 0:
                tracks.setdefault(point, []).append((image_id(index), position))
    # Image ids are written in reverse: the converter must sort them.
    order = list(range(num_images))[::-1]
    if text:
        (model / "cameras.txt").write_text(
            "# cameras\n"
            + "".join(f"{i} {name} {w} {h} {' '.join(map(str, p))}\n" for i, (name, w, h, p) in cameras.items())
        )
        lines = ["# images"]
        for index in order:
            pose = " ".join(repr(float(value)) for value in [*quaternions[index], *translations[index]])
            lines.append(f"{image_id(index)} {pose} {camera_ids[index]} {names[index]}")
            lines.append(" ".join(f"1.0 2.0 {point}" for point in observations[index]))
        (model / "images.txt").write_text("\n".join(lines) + "\n")
        (model / "points3D.txt").write_text(
            "".join(
                f"{point} 0 0 5 1 2 3 0.5 {' '.join(f'{i} {position}' for i, position in track)}\n"
                for point, track in tracks.items()
            )
        )
        return poses_w2c
    data = struct.pack("<Q", len(cameras))
    for i, (name, width, height, parameters) in cameras.items():
        data += struct.pack(f"<IiQQ{len(parameters)}d", i, MODEL_IDS[name], width, height, *parameters)
    (model / "cameras.bin").write_bytes(data)
    data = struct.pack("<Q", num_images)
    for index in order:
        data += struct.pack("<I7dI", image_id(index), *quaternions[index], *translations[index], camera_ids[index])
        data += names[index].encode() + b"\0" + struct.pack("<Q", len(observations[index]))
        data += b"".join(struct.pack("<ddq", 1.0, 2.0, point) for point in observations[index])
    (model / "images.bin").write_bytes(data)
    data = struct.pack("<Q", len(tracks))
    for point, track in tracks.items():
        data += struct.pack("<Q3d3BdQ", point, 0, 0, 5, 1, 2, 3, 0.5, len(track))
        data += b"".join(struct.pack("<II", *element) for element in track)
    (model / "points3D.bin").write_bytes(data)
    return poses_w2c
