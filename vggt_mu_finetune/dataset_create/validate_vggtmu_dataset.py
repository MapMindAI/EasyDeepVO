"""Validate a VGGT-μ training dataset made by convert_colmap_to_vggtmu.py and refresh its dataset_summary.json.

Checks every converted scene's metadata against the registry and decodes every referenced image. Exits with 1 on errors.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.logging_utils import configure_logging, get_logger

try:
    from . import vggtmu_dataset as dataset_format
except ImportError:
    import vggtmu_dataset as dataset_format

logger = get_logger(__name__)

# The loader casts poses to float32 before it makes them relative.
MAX_FLOAT32_POSE_ERROR = 1e-3  # of the trajectory's extent


def decoded_size(path: str) -> tuple[int, int] | None:
    """(width, height) of a fully decoded image, None if it is missing or broken."""
    try:
        with Image.open(path) as image:
            return image.convert("RGB").size
    except (OSError, ValueError, SyntaxError):  # PIL's errors for broken files
        return None


def array_errors(info: dict) -> list[str]:
    """Problems with the keys, shapes and types of a scene_info dict."""
    expected = {
        "image_paths": ("U", ()),
        "intrinsics": ("f", (3, 3)),
        "poses": ("f", (4, 4)),
        "pairs": ("i", (2,)),
        "overlaps": ("f", ()),
    }
    if not isinstance(info, dict) or info.keys() != expected.keys():
        return ["metadata is not a dict of " + ", ".join(expected)]
    errors = []
    for key, (kind, shape) in expected.items():
        array = info[key]
        if not isinstance(array, np.ndarray) or array.dtype.kind != kind:
            errors.append(f"{key} is not an array of kind {kind!r}")
        elif array.ndim == 0 or array.shape[1:] != shape:
            errors.append(f"{key} has shape {array.shape}")
    if not errors:
        if not len(info["image_paths"]) == len(info["intrinsics"]) == len(info["poses"]):
            errors.append("image_paths, intrinsics and poses differ in length")
        if len(info["pairs"]) != len(info["overlaps"]):
            errors.append("pairs and overlaps differ in length")
    return errors


def content_errors(info: dict, source: Path) -> list[str]:
    """Problems with the values of a well-formed scene_info dict."""
    errors = []
    outside = [path for path in info["image_paths"].tolist() if not Path(path).is_relative_to(source / "images")]
    if outside:
        errors.append(f"{len(outside)} images outside {source / 'images'}, e.g. {outside[0]}")
    if len(np.unique(info["image_paths"])) != len(info["image_paths"]):
        errors.append("duplicate image paths")
    invalid_poses = np.count_nonzero(~dataset_format.valid_poses(info["poses"]))
    if invalid_poses:
        errors.append(f"{invalid_poses} invalid poses")
    K = info["intrinsics"]
    pinhole = (K[:, [0, 1, 2, 2], [1, 0, 0, 1]] == 0).all() and (K[:, 2, 2] == 1).all()
    if not (np.isfinite(K).all() and pinhole and (K[:, [0, 1], [0, 1]] > 0).all()):
        errors.append("intrinsics that are not pinhole matrices")
    pairs, overlaps, num_images = info["pairs"], info["overlaps"], len(info["image_paths"])
    if ((pairs < 0) | (pairs >= num_images)).any():
        errors.append("pair indices out of range")
    if (pairs[:, 0] == pairs[:, 1]).any():
        errors.append("self-pairs")
    ordered = np.sort(pairs.astype(np.int64), axis=1)
    if len(np.unique(ordered[:, 0] * num_images + ordered[:, 1])) != len(pairs):
        errors.append("duplicate pairs")
    if not ((overlaps > 0) & (overlaps <= 1)).all():
        errors.append("overlaps outside (0, 1]")
    return errors


def scene_warnings(info: dict, statistics: dict) -> list[str]:
    warnings = []
    for graph in statistics["graphs"]:
        if graph["largest_component"] < dataset_format.LOADER_MAX_SEQUENCE_LENGTH:
            warnings.append(
                f"above overlap {graph['min_overlap']} at most {graph['largest_component']} images are connected, fewer "
                f"than the loader's longest sequence ({dataset_format.LOADER_MAX_SEQUENCE_LENGTH})"
            )
    poses_w2c = info["poses"]
    centers = -np.einsum("nji,nj->ni", poses_w2c[:, :3, :3], poses_w2c[:, :3, 3])
    extent = np.linalg.norm(np.ptp(centers, axis=0))
    if np.spacing(np.float32(np.abs(poses_w2c[:, :3, 3]).max())) > MAX_FLOAT32_POSE_ERROR * extent:
        warnings.append("the cameras are too far from the origin for the loader's float32 poses: recentre the model")
    return warnings


def validate_scene(entry: dict, dataset: Path, pool: ProcessPoolExecutor) -> tuple[list[str], list[str], list[str]]:
    """(errors, warnings, missing or undecodable images) of a converted scene."""
    path = dataset / entry["metadata_file"]
    if not path.is_file():
        return [f"{path} is missing"], [], []
    errors = []
    if dataset_format.file_sha256(path) != entry["metadata_sha256"]:
        errors.append(f"{path} changed since its conversion")
    unsupported = set(entry["camera_models"]) - set(dataset_format.SUPPORTED_CAMERA_MODELS)
    if unsupported:
        errors.append(f"unsupported camera models {sorted(unsupported)}")
    try:
        info = np.load(path, allow_pickle=True).item()
    except Exception as error:  # unpickling a damaged file can raise anything
        return errors + [f"{path} cannot be read: {error}"], [], []
    shape_errors = array_errors(info)
    if shape_errors:
        return errors + shape_errors, [], []
    errors += content_errors(info, Path(entry["source_path"]))
    if len(info["image_paths"]) != entry["num_registered_images"] or len(info["pairs"]) != entry["num_pairs"]:
        errors.append("image or pair counts differ from the registry")

    paths = info["image_paths"].tolist()
    sizes = list(pool.map(decoded_size, paths, chunksize=16))
    missing = [path for path, size in zip(paths, sizes) if size is None]
    if missing:
        errors.append(f"{len(missing)} images missing or undecodable, e.g. {missing[0]}")
    outside = sum(
        size is not None and not (0 < K[0, 2] < size[0] and 0 < K[1, 2] < size[1])
        for size, K in zip(sizes, info["intrinsics"])
    )
    if outside:
        errors.append(f"{outside} images do not contain their principal point")
    return errors, scene_warnings(info, entry["pair_statistics"]) if not errors else [], missing


def validate(dataset: Path, workers: int) -> dict:
    """Validate the dataset, write its summary with a "validation" section, and return it."""
    errors, warnings, missing_images = {}, {}, {}
    with dataset_format.dataset_lock(dataset):
        registry = dataset_format.load_registry(dataset)
        converted = {i: entry for i, entry in registry.items() if entry["status"] == dataset_format.CONVERTED}
        with ProcessPoolExecutor(workers) as pool:
            for scene_id, entry in converted.items():
                scene_errors, scene_warning_list, missing = validate_scene(entry, dataset, pool)
                for problems, found in (
                    (errors, scene_errors),
                    (warnings, scene_warning_list),
                    (missing_images, missing),
                ):
                    if found:
                        problems[scene_id] = found
                logger.info("%s: %s", scene_id, "INVALID" if scene_errors else "ok")
        # The loader reads every .npy file, registered or not.
        expected = {Path(entry["metadata_file"]).name for entry in converted.values()}
        for path in sorted((dataset / dataset_format.METADATA_FOLDER).glob("*.npy")):
            if path.name not in expected:
                errors[path.stem] = [f"{path} belongs to no converted scene but the loader would read it"]
        if not converted:
            errors["dataset"] = ["no converted scene"]
        summary = dataset_format.build_summary(registry, missing_images)
        summary["validation"] = {"errors": errors, "warnings": warnings}
        dataset_format.write_json(dataset / dataset_format.SUMMARY_FILE, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="The converter's --output")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count()), help="Processes decoding images")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    if not (dataset / dataset_format.REGISTRY_FILE).is_file():
        parser.error(f"no {dataset_format.REGISTRY_FILE} in {dataset}")
    summary = validate(dataset, args.workers)
    for level, problems in (("warning", summary["validation"]["warnings"]), ("error", summary["validation"]["errors"])):
        for scene_id, messages in problems.items():
            for message in messages:
                getattr(logger, level)("%s: %s", scene_id, message)
    logger.info("report written to %s", dataset / dataset_format.SUMMARY_FILE)
    return int(bool(summary["validation"]["errors"]))


if __name__ == "__main__":
    configure_logging()
    sys.exit(main())
