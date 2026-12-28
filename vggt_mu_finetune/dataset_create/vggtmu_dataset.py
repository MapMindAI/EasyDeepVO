"""The metadata-only VGGT-μ training dataset: scene files, registry, summary.

<dataset>/prep_scene_info/<scene id>.npy   one dict per converted scene, read by vggtmu.train.data
<dataset>/dataset_registry.json            every scene ever processed, by scene id
<dataset>/dataset_summary.json             totals over the registry
"""

import contextlib
import fcntl
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

METADATA_FOLDER = "prep_scene_info"
REGISTRY_FILE = "dataset_registry.json"
SUMMARY_FILE = "dataset_summary.json"

CONVERTED = "converted"
SKIPPED_DISTORTION = "skipped_distortion"
FAILED = "failed"

SUPPORTED_CAMERA_MODELS = ("PINHOLE", "SIMPLE_PINHOLE")
# vggtmu.train.data builds one graph per threshold from the pairs with threshold < overlap < 1.
LOADER_MIN_OVERLAPS = (0.01, 0.35)
LOADER_MAX_SEQUENCE_LENGTH = 24
HISTOGRAM_BINS = 10
ROTATION_TOLERANCE = 1e-6


def scene_id_for(source: Path) -> str:
    """Folder name plus a hash of the canonical path, so equal folder names never collide."""
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", source.name)
    return f"{name}_{hashlib.sha256(str(source).encode()).hexdigest()[:12]}"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextlib.contextmanager
def atomic_write(path: Path):
    """A binary file that replaces path only once it is completely written."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        with open(temporary, "wb") as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, content: dict) -> None:
    with atomic_write(path) as file:
        file.write((json.dumps(content, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())


@contextlib.contextmanager
def dataset_lock(dataset: Path):
    """Exclusive lock on the dataset folder, so that two converters cannot lose each other's registry updates."""
    descriptor = os.open(dataset, os.O_RDONLY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{dataset} is in use by another converter or validator") from None
        yield
    finally:
        os.close(descriptor)


def load_registry(dataset: Path) -> dict[str, dict]:
    path = dataset / REGISTRY_FILE
    return json.loads(path.read_text())["scenes"] if path.is_file() else {}


def write_registry(dataset: Path, registry: dict[str, dict]) -> None:
    write_json(dataset / REGISTRY_FILE, {"scenes": registry})


def valid_poses(poses: np.ndarray) -> np.ndarray:
    """(N, 4, 4) -> (N,) finite rigid transformations with a proper rotation."""
    finite = np.isfinite(poses).all(axis=(1, 2))
    rotations = np.where(finite[:, None, None], poses[:, :3, :3], 0.0)
    orthogonal = np.abs(rotations @ rotations.transpose(0, 2, 1) - np.eye(3)).max(axis=(1, 2)) < ROTATION_TOLERANCE
    return finite & orthogonal & (np.linalg.det(rotations) > 0) & (poses[:, 3] == [0, 0, 0, 1]).all(axis=1)


def pair_statistics(num_images: int, pairs: np.ndarray, overlaps: np.ndarray) -> dict:
    """Overlap histogram and, per loader threshold, the size and connectivity of the graph the loader will build."""
    graphs = []
    for min_overlap in LOADER_MIN_OVERLAPS:
        kept = pairs[(overlaps > min_overlap) & (overlaps < 1.0)]
        graph = coo_matrix((np.ones(len(kept), dtype=np.int8), (kept[:, 0], kept[:, 1])), shape=(num_images,) * 2)
        sizes = np.bincount(connected_components(graph, directed=False)[1])
        sizes = sizes[sizes > 1]
        graphs.append(
            {
                "min_overlap": min_overlap,
                "num_pairs": len(kept),
                "connected_images": int(sizes.sum()),
                "components": len(sizes),
                "largest_component": int(sizes.max(initial=0)),
            }
        )
    return {
        "overlap_histogram": np.histogram(overlaps, bins=HISTOGRAM_BINS, range=(0.0, 1.0))[0].tolist(),
        "perfect_overlap_pairs": int(np.count_nonzero(overlaps == 1.0)),
        "graphs": graphs,
    }


def build_summary(registry: dict[str, dict], missing_images: dict[str, list[str]] | None = None) -> dict:
    """Totals over the registry. missing_images (scene id -> paths) adds what a validation found."""
    statuses = Counter(entry["status"] for entry in registry.values())
    converted = {scene_id: entry for scene_id, entry in registry.items() if entry["status"] == CONVERTED}
    statistics = [entry["pair_statistics"] for entry in converted.values()]
    histogram = np.sum([s["overlap_histogram"] for s in statistics], axis=0, dtype=int) if statistics else []
    missing = {scene_id: entry["missing_images"] for scene_id, entry in registry.items() if "missing_images" in entry}
    missing.update(missing_images or {})
    return {
        "converted_scenes": statuses[CONVERTED],
        "skipped_scenes": statuses[SKIPPED_DISTORTION],
        "failed_scenes": statuses[FAILED],
        "registered_images": sum(entry["num_registered_images"] for entry in converted.values()),
        "stored_image_pairs": sum(entry["num_pairs"] for entry in converted.values()),
        "valid_image_pairs": sum(entry["num_valid_pairs"] for entry in converted.values()),
        "perfect_overlap_pairs": sum(s["perfect_overlap_pairs"] for s in statistics),
        "overlap_histogram": {
            f"{index / HISTOGRAM_BINS:.1f}-{(index + 1) / HISTOGRAM_BINS:.1f}": int(count)
            for index, count in enumerate(histogram)
        },
        "loader_pairs": {
            str(min_overlap): sum(s["graphs"][index]["num_pairs"] for s in statistics)
            for index, min_overlap in enumerate(LOADER_MIN_OVERLAPS)
        },
        "connectivity": {scene_id: entry["pair_statistics"]["graphs"] for scene_id, entry in converted.items()},
        "unsupported_cameras": [
            {
                "source_path": entry["source_path"],
                "camera_models": sorted({c["model"] for c in entry["unsupported_cameras"]}),
            }
            for entry in registry.values()
            if entry["status"] == SKIPPED_DISTORTION
        ],
        "failures": [
            {"source_path": entry["source_path"], "reason": entry["reason"]}
            for entry in registry.values()
            if entry["status"] == FAILED
        ],
        "missing_images": missing,
    }
