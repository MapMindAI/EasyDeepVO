"""Build a SALAD places manifest from COLMAP reconstructions (e.g. 3D Gaussian Splatting captures).

Walks --data-root for scene folders holding sparse/0/images.bin (or images.txt; sparse/ directly also works) next
to images/. Each scene becomes one city. Places come from co-visibility, which needs no metric scale: a seed image
and the images that see at least PLACE_SHARED_FRACTION of its 3D points form a place; images that see at least
BUFFER_SHARED_FRACTION are left out of later places, so places of one scene rarely overlap (they are each other's
negatives within a batch). Members must be MIN_SPACING_STEPS median camera steps apart or MIN_ANGLE_DEGREES apart in
viewing direction, so consecutive video frames do not make near-duplicate positives.

The same capture processed twice would give the same spot as two places, a false negative in the same batch (scenes
batch in name order). So scenes are kept largest first, and a scene is dropped when DUPLICATE_FRACTION of its place
images are byte-identical (MD5) to images of a kept scene; re-encoded copies are not caught: list them in
--exclude-scenes. Writes --output-dir/places.json with image_root = --data-root relative to it.
"""

import argparse
import fnmatch
import hashlib
import os
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

from common.logging_utils import configure_logging, get_logger

from .prepare_retrieval import MIN_IMAGES_PER_PLACE, write_places_manifest

logger = get_logger(__name__)

PLACE_SHARED_FRACTION = 0.1
BUFFER_SHARED_FRACTION = 0.05
MIN_SPACING_STEPS = 2.0
MIN_ANGLE_DEGREES = 30.0
DUPLICATE_FRACTION = 0.2
MODEL_FOLDERS = ("sparse/0", "sparse")


class RegisteredImage(NamedTuple):
    points: np.ndarray  # ids of the observed 3D points
    center: np.ndarray  # camera center in the model frame
    direction: np.ndarray  # unit optical axis in the model frame


def _registered_image(quaternion_wxyz, translation_w2c, points: np.ndarray) -> RegisteredImage:
    w, x, y, z = quaternion_wxyz
    rotation_w2c = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    center = -rotation_w2c.T @ np.asarray(translation_w2c, dtype=np.float64)
    return RegisteredImage(points[points >= 0], center, rotation_w2c[2] / np.linalg.norm(rotation_w2c[2]))


def _read_images_binary(path: Path) -> dict[str, RegisteredImage]:
    data = path.read_bytes()
    (count,) = struct.unpack_from("<Q", data, 0)
    offset = 8
    images = {}
    for _ in range(count):
        pose = struct.unpack_from("<7d", data, offset + 4)  # after the image id
        offset += 4 + 7 * 8 + 4  # image id, quaternion, translation, camera id
        end = data.index(b"\0", offset)
        name = data[offset:end].decode()
        (points,) = struct.unpack_from("<Q", data, end + 1)
        offset = end + 1 + 8
        observations = np.frombuffer(
            data, dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<i8")], count=points, offset=offset
        )
        offset += points * 24
        images[name] = _registered_image(pose[:4], pose[4:], observations["id"].copy())
    return images


def _read_images_text(path: Path) -> dict[str, RegisteredImage]:
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    images = {}
    for header, observations in zip(lines[0::2], lines[1::2]):
        fields = header.split(maxsplit=9)
        pose = [float(value) for value in fields[1:8]]
        points = np.asarray(observations.split()[2::3], dtype=np.int64)
        images[fields[9]] = _registered_image(pose[:4], pose[4:], points)
    return images


def find_scenes(data_root: Path) -> list[tuple[Path, Path]]:
    """(scene folder, COLMAP model folder) for every folder under data_root with a model and images/."""
    scenes = []
    for folder, subfolders, _ in os.walk(data_root):
        folder = Path(folder)
        model = next(
            (
                folder / name
                for name in MODEL_FOLDERS
                if any((folder / name / f"images.{s}").is_file() for s in ("bin", "txt"))
            ),
            None,
        )
        if model is not None and (folder / "images").is_dir():
            scenes.append((folder, model))
            subfolders.clear()
        else:
            subfolders[:] = sorted(name for name in subfolders if not name.startswith(("images", "sparse", ".")))
    return scenes


def camera_step(images: dict[str, RegisteredImage]) -> float:
    """Median distance between consecutive images (names sorted within each image folder): the scene's scale."""
    steps = []
    for folder in {name.rpartition("/")[0] for name in images}:
        names = sorted(name for name in images if name.rpartition("/")[0] == folder)
        centers = np.array([images[name].center for name in names])
        steps.extend(np.linalg.norm(np.diff(centers, axis=0), axis=1))
    steps = np.asarray(steps)
    steps = steps[steps > 0]
    return float(np.median(steps)) if len(steps) else 0.0


def covisibility_places(images: dict[str, RegisteredImage]) -> list[list[str]]:
    """Greedy places, seeds in decreasing number of observed points. Candidates join in decreasing shared points,
    each only if it is MIN_SPACING_STEPS camera steps or MIN_ANGLE_DEGREES of viewing direction from every member."""
    names = sorted(images, key=lambda name: (-len(images[name].points), name))
    centers = np.array([images[name].center for name in names]).reshape(-1, 3)
    directions = np.array([images[name].direction for name in names]).reshape(-1, 3)
    min_spacing = MIN_SPACING_STEPS * camera_step(images)
    min_cosine = np.cos(np.radians(MIN_ANGLE_DEGREES))
    viewers: dict[int, list[int]] = {}
    for number, name in enumerate(names):
        for point in images[name].points.tolist():
            viewers.setdefault(point, []).append(number)
    used = np.zeros(len(names), dtype=bool)
    places = []
    for seed, name in enumerate(names):
        seed_points = len(images[name].points)
        if used[seed] or seed_points == 0:
            continue
        shared = Counter(other for point in images[name].points.tolist() for other in viewers[point])
        members = [seed]
        for other, count in shared.most_common():
            if count < PLACE_SHARED_FRACTION * seed_points:
                break
            if used[other] or other == seed:
                continue
            far = np.linalg.norm(centers[members] - centers[other], axis=1) >= min_spacing
            turned = directions[members] @ directions[other] <= min_cosine
            if np.all(far | turned):
                members.append(other)
        used[[other for other, count in shared.items() if count >= BUFFER_SHARED_FRACTION * seed_points]] = True
        used[seed] = True
        if len(members) >= MIN_IMAGES_PER_PLACE:
            places.append(sorted(names[member] for member in members))
    return places


def scene_places(data_root: Path, scene: Path, model: Path, skip_folders: list[str]) -> tuple[list[dict], set[str]]:
    """The scene's places and the MD5 digests of their images."""
    images_bin = model / "images.bin"
    images = _read_images_binary(images_bin) if images_bin.is_file() else _read_images_text(model / "images.txt")
    image_folder = scene / "images"
    present = {
        (Path(folder) / file).relative_to(image_folder).as_posix()
        for folder, _, files in os.walk(image_folder)
        for file in files
    }
    missing = len(set(images) - present)
    if missing:
        logger.warning("%s: %d of %d registered images missing from images/", scene, missing, len(images))
    kept = {name: image for name, image in images.items() if name in present and name.split("/")[0] not in skip_folders}
    city = scene.relative_to(data_root).as_posix()
    prefix = image_folder.relative_to(data_root).as_posix()
    places = [
        {"key": f"{city}:{number:06d}", "city": city, "images": [f"{prefix}/{name}" for name in names]}
        for number, names in enumerate(covisibility_places(kept))
    ]
    digests = {
        hashlib.md5((data_root / image).read_bytes()).hexdigest() for place in places for image in place["images"]
    }
    return places, digests


def drop_duplicate_scenes(scenes: dict[str, tuple[list[dict], set[str]]]) -> list[dict]:
    """Places of the scenes kept largest first, without scenes mostly made of images of a kept scene."""
    owner: dict[str, str] = {}
    places = []
    for city in sorted(scenes, key=lambda city: (-len(scenes[city][1]), city)):
        city_places, digests = scenes[city]
        shared = Counter(owner[digest] for digest in digests if digest in owner)
        if digests and sum(shared.values()) >= DUPLICATE_FRACTION * len(digests):
            original, count = shared.most_common(1)[0]
            logger.warning("dropping %s: %d of %d images also in %s", city, count, len(digests), original)
            continue
        owner.update((digest, city) for digest in digests if digest not in owner)
        places += city_places
    return sorted(places, key=lambda place: place["key"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="Searched recursively for COLMAP scenes")
    parser.add_argument("--output-dir", type=Path, required=True, help="Writes places.json under it")
    parser.add_argument(
        "--skip-image-folders",
        nargs="*",
        default=[],
        help="Subfolders of images/ to leave out, e.g. up down for cube-map captures (sky and ground views)",
    )
    parser.add_argument(
        "--exclude-scenes",
        nargs="*",
        default=[],
        help="Scene paths (relative to --data-root, shell patterns) to leave out, e.g. '*_wrong_stereo_extrinsic'",
    )
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="Scenes read in parallel")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    scenes = [
        (scene, model)
        for scene, model in find_scenes(data_root)
        if not any(fnmatch.fnmatch(scene.relative_to(data_root).as_posix(), pattern) for pattern in args.exclude_scenes)
    ]
    logger.info("found %d COLMAP scenes under %s (after --exclude-scenes)", len(scenes), data_root)
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [
            pool.submit(scene_places, data_root, scene, model, args.skip_image_folders) for scene, model in scenes
        ]
        for (scene, _), future in zip(scenes, futures):
            try:
                results[scene.relative_to(data_root).as_posix()] = future.result()
            except Exception:
                logger.exception("skipping %s", scene)
    write_places_manifest(args.output_dir, data_root, drop_duplicate_scenes(results))


if __name__ == "__main__":
    configure_logging()
    main()
