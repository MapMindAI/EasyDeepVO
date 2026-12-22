"""Build a SALAD places manifest from COLMAP reconstructions (e.g. 3D Gaussian Splatting captures).

Walks --data-root for scene folders holding sparse/0/images.bin (or images.txt; sparse/ directly also works) next
to images/. Each scene becomes one city. Places come from co-visibility, which needs no metric scale: a seed image
and the images that see at least PLACE_SHARED_FRACTION of its 3D points form a place; images that see at least
BUFFER_SHARED_FRACTION are left out of later places, so places of one scene rarely overlap (they are each other's
negatives within a batch). Writes --output-dir/places.json with image_root = --data-root relative to it.
"""

import argparse
import os
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common.logging_utils import configure_logging, get_logger

from .prepare_retrieval import MIN_IMAGES_PER_PLACE, write_places_manifest

logger = get_logger(__name__)

PLACE_SHARED_FRACTION = 0.25
BUFFER_SHARED_FRACTION = 0.1
MODEL_FOLDERS = ("sparse/0", "sparse")


def _read_images_binary(path: Path) -> dict[str, np.ndarray]:
    """images.bin -> {image name: ids of the 3D points it observes}."""
    data = path.read_bytes()
    (count,) = struct.unpack_from("<Q", data, 0)
    offset = 8
    images = {}
    for _ in range(count):
        offset += 4 + 7 * 8 + 4  # image id, quaternion, translation, camera id
        end = data.index(b"\0", offset)
        name = data[offset:end].decode()
        (points,) = struct.unpack_from("<Q", data, end + 1)
        offset = end + 1 + 8
        observations = np.frombuffer(
            data, dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<i8")], count=points, offset=offset
        )
        offset += points * 24
        images[name] = observations["id"][observations["id"] >= 0]
    return images


def _read_images_text(path: Path) -> dict[str, np.ndarray]:
    """images.txt -> {image name: ids of the 3D points it observes}."""
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    images = {}
    for header, observations in zip(lines[0::2], lines[1::2]):
        ids = np.asarray(observations.split()[2::3], dtype=np.int64)
        images[header.split(maxsplit=9)[9]] = ids[ids >= 0]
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


def covisibility_places(observed: dict[str, np.ndarray]) -> list[list[str]]:
    """Greedy places, seeds in decreasing number of observed points."""
    names = sorted(observed, key=lambda name: (-len(observed[name]), name))
    viewers: dict[int, list[int]] = {}
    for number, name in enumerate(names):
        for point in observed[name].tolist():
            viewers.setdefault(point, []).append(number)
    used = np.zeros(len(names), dtype=bool)
    places = []
    for seed, name in enumerate(names):
        seed_points = len(observed[name])
        if used[seed] or seed_points == 0:
            continue
        shared = Counter(other for point in observed[name].tolist() for other in viewers[point])
        members = [seed] + [
            other
            for other, count in shared.items()
            if other != seed and not used[other] and count >= PLACE_SHARED_FRACTION * seed_points
        ]
        used[[other for other, count in shared.items() if count >= BUFFER_SHARED_FRACTION * seed_points]] = True
        used[seed] = True
        if len(members) >= MIN_IMAGES_PER_PLACE:
            places.append(sorted(names[member] for member in members))
    return places


def scene_places(data_root: Path, scene: Path, model: Path, skip_folders: list[str]) -> list[dict]:
    images_bin = model / "images.bin"
    observed = _read_images_binary(images_bin) if images_bin.is_file() else _read_images_text(model / "images.txt")
    image_folder = scene / "images"
    present = {
        (Path(folder) / file).relative_to(image_folder).as_posix()
        for folder, _, files in os.walk(image_folder)
        for file in files
    }
    missing = len(set(observed) - present)
    if missing:
        logger.warning("%s: %d of %d registered images missing from images/", scene, missing, len(observed))
    kept = {
        name: points for name, points in observed.items() if name in present and name.split("/")[0] not in skip_folders
    }
    city = scene.relative_to(data_root).as_posix()
    prefix = image_folder.relative_to(data_root).as_posix()
    return [
        {"key": f"{city}:{number:06d}", "city": city, "images": [f"{prefix}/{name}" for name in names]}
        for number, names in enumerate(covisibility_places(kept))
    ]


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
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="Scenes read in parallel")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    scenes = find_scenes(data_root)
    logger.info("found %d COLMAP scenes under %s", len(scenes), data_root)
    places = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [
            pool.submit(scene_places, data_root, scene, model, args.skip_image_folders) for scene, model in scenes
        ]
        for (scene, _), future in zip(scenes, futures):
            try:
                places += future.result()
            except Exception:
                logger.exception("skipping %s", scene)
    write_places_manifest(args.output_dir, data_root, places)


if __name__ == "__main__":
    configure_logging()
    main()
