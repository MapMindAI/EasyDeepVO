"""Register COLMAP scenes in a metadata-only VGGT-μ training dataset.

Finds the scenes (sparse/0/ with cameras, images and points3D in .bin or .txt, next to images/) under every --input
and writes one prep_scene_info/<scene id>.npy each, holding absolute paths of the original images. Runs append: scenes
already in the registry are left alone unless --retry or --rebuild asks for them. See vggt_mu_finetune/dataset_create/README.md.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image
from scipy.sparse import csr_matrix

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.logging_utils import configure_logging, get_logger

try:
    from . import vggtmu_dataset as dataset_format
except ImportError:
    import vggtmu_dataset as dataset_format

logger = get_logger(__name__)

MODEL_FOLDER = Path("sparse/0")
MODEL_FILES = ("cameras", "images", "points3D")
COVISIBILITY_BLOCK = 256  # images per block of the sparse product
IMAGE_READERS = 8  # threads per scene, for image headers


class ConversionError(Exception):
    """A scene that cannot be converted; details go into its registry entry."""

    def __init__(self, reason: str, **details) -> None:
        super().__init__(reason)
        self.details = details


def find_scenes(root: Path) -> list[Path]:
    """Canonical paths of the folders under root (root included) that hold a sparse/0 model, even an incomplete one."""
    scenes, visited = [], set()
    for folder, subfolders, _ in os.walk(root, followlinks=True):
        canonical = Path(folder).resolve()
        if canonical in visited:
            subfolders.clear()
            continue
        visited.add(canonical)
        model = canonical / MODEL_FOLDER
        if any((model / f"{name}{suffix}").is_file() for name in MODEL_FILES for suffix in (".bin", ".txt")):
            scenes.append(canonical)
            subfolders.clear()
        else:
            subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
    return scenes


def covisibility_pairs(point_ids: list[np.ndarray], min_shared_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (i < j) sharing at least min_shared_points 3D points, and shared / min(points of i, points of j).

    The product of the sparse image x point matrix with its transpose only visits images that share a point; it runs in
    blocks of images so that weak pairs are dropped before the next block.
    """
    point_ids = [np.unique(ids) for ids in point_ids]
    counts = np.array([len(ids) for ids in point_ids], dtype=np.int64)
    points, columns = np.unique(np.concatenate(point_ids), return_inverse=True)
    observed = csr_matrix(
        (np.ones(len(columns), dtype=np.int32), columns, np.concatenate([[0], np.cumsum(counts)])),
        shape=(len(counts), len(points)),
    )
    viewers = observed.T.tocsr()
    pairs, overlaps = [], []
    for start in range(0, len(counts), COVISIBILITY_BLOCK):
        shared = (observed[start : start + COVISIBILITY_BLOCK] @ viewers).tocoo()
        first, second = shared.row.astype(np.int64) + start, shared.col.astype(np.int64)
        kept = (first < second) & (shared.data >= min_shared_points)
        first, second, common = first[kept], second[kept], shared.data[kept]
        order = np.lexsort((second, first))
        pairs.append(np.stack([first, second], axis=1)[order].astype(np.int32))
        overlaps.append((common / np.minimum(counts[first], counts[second]))[order].astype(np.float32))
    return np.concatenate(pairs), np.concatenate(overlaps)


def check_images(paths: list[Path], sizes: list[tuple[int, int]]) -> None:
    """Every image opens and has the (width, height) of its COLMAP camera, else its intrinsics would be wrong."""

    def read_size(path: Path) -> tuple[int, int] | None:
        try:
            with Image.open(path) as image:
                return image.size
        except OSError:
            return None

    with ThreadPoolExecutor(IMAGE_READERS) as pool:
        found = list(pool.map(read_size, paths))
    missing = [str(path) for path, size in zip(paths, found) if size is None]
    if missing:
        raise ConversionError(f"{len(missing)} of {len(paths)} images missing or unreadable", missing_images=missing)
    wrong = [index for index, size in enumerate(found) if size != sizes[index]]
    if wrong:
        index = wrong[0]
        raise ConversionError(
            f"{len(wrong)} of {len(paths)} images differ in size from their camera, e.g. {paths[index]} is "
            f"{found[index]}, its camera {sizes[index]}"
        )


def read_scene(source: Path, min_shared_points: int, entry: dict) -> dict:
    """The scene_info dict of a scene. Fills entry with what is known so far, also when it raises."""
    model_folder = source / MODEL_FOLDER
    for suffix in (".bin", ".txt"):
        if all((model_folder / f"{name}{suffix}").is_file() for name in MODEL_FILES):
            break
    else:
        raise ConversionError(f"incomplete COLMAP model in {model_folder}")
    model = pycolmap.Reconstruction()
    (model.read_binary if suffix == ".bin" else model.read_text)(model_folder)

    images = [model.images[image_id] for image_id in sorted(model.reg_image_ids())]
    if not images:
        raise ConversionError("no registered images")
    cameras = {camera_id: model.cameras[camera_id] for camera_id in sorted({image.camera_id for image in images})}
    entry["num_registered_images"] = len(images)
    entry["camera_models"] = sorted({camera.model_name for camera in cameras.values()})
    unsupported = [
        {"camera_id": camera_id, "model": camera.model_name}
        for camera_id, camera in cameras.items()
        if camera.model_name not in dataset_format.SUPPORTED_CAMERA_MODELS
    ]
    if unsupported:
        raise ConversionError(
            "unsupported or distortion-capable cameras: "
            + ", ".join(f"camera {camera['camera_id']} ({camera['model']})" for camera in unsupported),
            status=dataset_format.SKIPPED_DISTORTION,
            unsupported_cameras=unsupported,
        )

    for camera_id, camera in cameras.items():
        K = camera.calibration_matrix()
        inside = 0 < K[0, 2] < camera.width and 0 < K[1, 2] < camera.height
        if not (np.isfinite(K).all() and K[0, 0] > 0 and K[1, 1] > 0 and inside):
            raise ConversionError(f"invalid intrinsics of camera {camera_id}: {camera.params.tolist()}")
    poses_w2c = np.tile(np.eye(4), (len(images), 1, 1))
    poses_w2c[:, :3] = [image.cam_from_world().matrix() for image in images]
    invalid = np.flatnonzero(~dataset_format.valid_poses(poses_w2c))
    if len(invalid):
        raise ConversionError(f"{len(invalid)} invalid poses, e.g. of {images[invalid[0]].name}")

    paths = [source / "images" / image.name for image in images]
    check_images(paths, [(cameras[image.camera_id].width, cameras[image.camera_id].height) for image in images])

    known_points = np.sort(np.fromiter(model.point3D_ids(), dtype=np.uint64))
    point_ids = []
    for image in images:
        ids = np.fromiter((point.point3D_id for point in image.get_observation_points2D()), dtype=np.uint64)
        # Not np.isin: it would go through all the points of the scene again for every image.
        found = np.searchsorted(known_points, ids, side="right") > np.searchsorted(known_points, ids, side="left")
        point_ids.append(ids[found])
    pairs, overlaps = covisibility_pairs(point_ids, min_shared_points)
    return {
        "image_paths": np.array([str(path) for path in paths]),
        "intrinsics": np.stack([cameras[image.camera_id].calibration_matrix() for image in images]),
        "poses": poses_w2c,
        "pairs": pairs,
        "overlaps": overlaps,
    }


def convert_scene(source: Path, dataset: Path, min_shared_points: int) -> dict:
    """Write the scene's metadata file if it converts, and return its registry entry either way."""
    entry = {
        "scene_id": dataset_format.scene_id_for(source),
        "source_path": str(source),
        "status": dataset_format.FAILED,
        "metadata_file": None,
        "num_registered_images": 0,
        "num_pairs": 0,
        "num_valid_pairs": 0,
        "camera_models": [],
        "reason": None,
        "min_shared_points": min_shared_points,
    }
    try:
        scene_info = read_scene(source, min_shared_points, entry)
        statistics = dataset_format.pair_statistics(
            len(scene_info["image_paths"]), scene_info["pairs"], scene_info["overlaps"]
        )
        num_valid_pairs = statistics["graphs"][0]["num_pairs"]
        if num_valid_pairs == 0:
            raise ConversionError("no image pair survives the loader's overlap thresholds")
        metadata_file = f"{dataset_format.METADATA_FOLDER}/{entry['scene_id']}.npy"
        with dataset_format.atomic_write(dataset / metadata_file) as file:
            np.save(file, scene_info, allow_pickle=True)
        entry.update(
            status=dataset_format.CONVERTED,
            metadata_file=metadata_file,
            metadata_sha256=dataset_format.file_sha256(dataset / metadata_file),
            num_pairs=len(scene_info["pairs"]),
            num_valid_pairs=num_valid_pairs,
            pair_statistics=statistics,
        )
    except ConversionError as error:
        entry.update(reason=str(error), **error.details)
    except Exception as error:  # one unreadable scene must not stop the others
        entry["reason"] = f"{type(error).__name__}: {error}"
    entry["converted_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return entry


def has_metadata(entry: dict | None, dataset: Path) -> bool:
    return (
        entry is not None
        and entry["status"] == dataset_format.CONVERTED
        and (dataset / entry["metadata_file"]).is_file()
    )


def needs_conversion(entry: dict | None, dataset: Path, retry: bool, rebuild: bool) -> bool:
    if has_metadata(entry, dataset):
        return rebuild
    return entry is None or entry["status"] == dataset_format.CONVERTED or retry


def log_entry(entry: dict) -> None:
    if entry["status"] == dataset_format.CONVERTED:
        logger.info(
            "converted %s: %d images, %d pairs (%s)",
            entry["source_path"],
            entry["num_registered_images"],
            entry["num_pairs"],
            ", ".join(
                f"{g['num_pairs']} above {g['min_overlap']} linking {g['connected_images']} images"
                for g in entry["pair_statistics"]["graphs"]
            ),
        )
    elif entry["status"] == dataset_format.SKIPPED_DISTORTION:
        logger.warning(
            "SKIPPED %s: %s. Undistort it yourself (e.g. colmap image_undistorter), then run again with --retry.",
            entry["source_path"],
            entry["reason"],
        )
    else:
        logger.error("FAILED %s: %s", entry["source_path"], entry["reason"])


def record(entry: dict, registry: dict[str, dict], dataset: Path) -> None:
    """Add the entry to the registry. A failed rebuild keeps the scene's previous metadata and entry."""
    previous = registry.get(entry["scene_id"])
    log_entry(entry)
    if entry["status"] != dataset_format.CONVERTED and has_metadata(previous, dataset):
        logger.error("keeping the previous metadata of %s", entry["source_path"])
        failure = {key: entry[key] for key in ("status", "reason", "converted_at")}
        entry = {**previous, "failed_rebuild": failure}
    registry[entry["scene_id"]] = entry
    dataset_format.write_registry(dataset, registry)
    dataset_format.write_json(dataset / dataset_format.SUMMARY_FILE, dataset_format.build_summary(registry))


def convert(
    inputs: list[Path], dataset: Path, min_shared_points: int, workers: int, retry: bool = False, rebuild: bool = False
) -> list[dict]:
    """Convert the scenes under inputs that need it, and return the entries of this run."""
    scenes = []
    for root in inputs:
        found = find_scenes(root)
        if not found:
            logger.warning("no COLMAP scene (sparse/0) under %s", root)
        scenes += found
    scenes = sorted(set(scenes))
    (dataset / dataset_format.METADATA_FOLDER).mkdir(parents=True, exist_ok=True)
    entries = []
    with dataset_format.dataset_lock(dataset):
        registry = dataset_format.load_registry(dataset)
        pending = [
            scene
            for scene in scenes
            if needs_conversion(registry.get(dataset_format.scene_id_for(scene)), dataset, retry, rebuild)
        ]
        logger.info("%d scenes found, %d already registered", len(scenes), len(scenes) - len(pending))
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(convert_scene, scene, dataset, min_shared_points) for scene in pending]
            for future in as_completed(futures):
                entries.append(future.result())
                record(entries[-1], registry, dataset)
    return entries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Scenes, or folders searched for scenes")
    parser.add_argument("--output", type=Path, required=True, help="Dataset folder, created or appended to")
    parser.add_argument("--retry", action="store_true", help="Convert skipped and failed scenes under --input again")
    parser.add_argument("--rebuild", action="store_true", help="Convert converted scenes under --input again")
    parser.add_argument("--min-shared-points", type=int, default=15, help="Drop pairs sharing fewer 3D points")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count()), help="Scenes converted in parallel")
    args = parser.parse_args()
    for path in args.input:
        if not path.is_dir():
            parser.error(f"--input {path} is not a folder")
    if args.min_shared_points < 1 or args.workers < 1:
        parser.error("--min-shared-points and --workers must be at least 1")
    return args


def main() -> int:
    args = parse_args()
    dataset = args.output.resolve()
    entries = convert(args.input, dataset, args.min_shared_points, args.workers, args.retry, args.rebuild)
    summary = dataset_format.build_summary(dataset_format.load_registry(dataset))
    logger.info(
        "dataset %s: %d converted, %d skipped, %d failed scenes; %d images, %d valid pairs",
        dataset,
        *(summary[f"{status}_scenes"] for status in ("converted", "skipped", "failed")),
        summary["registered_images"],
        summary["valid_image_pairs"],
    )
    return int(any(entry["status"] == dataset_format.FAILED for entry in entries))


if __name__ == "__main__":
    configure_logging()
    sys.exit(main())
