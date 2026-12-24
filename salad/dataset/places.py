"""Places for SALAD training, the held-out place split, and image lists for retrieval validation.

Two training data sources are supported:
- places manifest (`places.json`, format vggtmu_salad_places_v1; see docs/salad_dataset_format.md), and
- GSV-Cities layout (https://github.com/amaralibey/gsv-cities): Dataframes/<City>.csv with columns place_id, year,
  month, northdeg, city_id, lat, lon, panoid, one row per image, and Images/<city_id>/ holding
  <city_id>_<place_id:07d>_<year:04d>_<month:02d>_<northdeg:03d>_<lat>_<lon>_<panoid>.jpg. Files are matched to rows
  by (place_id, year, month, panoid) parsed from the name, so neither the float formatting of lat/lon nor the
  extension's case matters.

Images reach the model as uint8 (3, H, W) RGB; the encoder converts them to [0, 1] and normalizes them once.
"""

import csv
import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import Dataset, Sampler

from common.logging_utils import get_logger

from vggt_mu.run_vggt_mu_onnx import IMAGE_SUFFIXES, center_crop_resize

from ..config import TrainConfig

logger = get_logger(__name__)

PLACES_MANIFEST_NAME = "places.json"
PLACES_MANIFEST_FORMAT = "vggtmu_salad_places_v1"
MIN_IMAGES_PER_PLACE = 4  # written by the prepare scripts


class ImageLoadError(RuntimeError):
    pass


def load_image(path: Path, height: int, width: int, resize_mode: str) -> np.ndarray:
    """(3, height, width) uint8 RGB. center_crop is exactly run_vggt_mu_onnx.center_crop_resize (times 255)."""
    image_bgr = cv2.imread(str(path))
    if image_bgr is None:
        raise ImageLoadError(f"Cannot read image {path}")
    if resize_mode == "center_crop":
        image, _ = center_crop_resize(image_bgr, width, height)
        return np.round(image * 255).astype(np.uint8)
    interpolation = cv2.INTER_AREA if image_bgr.shape[1] > width else cv2.INTER_LINEAR
    resized = cv2.resize(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), (width, height), interpolation=interpolation)
    return np.ascontiguousarray(resized.transpose(2, 0, 1))


def worker_init(_: int) -> None:
    cv2.setNumThreads(0)


@dataclass
class CityStatistics:
    csv_rows: int = 0
    missing_files: int = 0
    unmatched_files: int = 0
    places: int = 0
    kept_places: int = 0
    kept_images: int = 0


@dataclass
class PlacesIndex:
    """The images of every place with at least min_images_per_place files; labels are dense across cities."""

    root: Path
    cities: list[str]
    image_paths: list[str] = field(default_factory=list)  # relative to root
    image_labels: list[int] = field(default_factory=list)
    place_keys: list[str] = field(default_factory=list)  # unique place id, by label
    place_city: list[int] = field(default_factory=list)  # index into cities, by label
    place_images: list[np.ndarray] = field(default_factory=list)  # image indices, by label
    statistics: dict[str, CityStatistics] = field(default_factory=dict)
    missing_examples: list[str] = field(default_factory=list)
    source: str = "gsv"  # "gsv" or "manifest"

    @property
    def num_places(self) -> int:
        return len(self.place_keys)

    def add_place(self, key: str, city_number: int, paths: list[str]) -> None:
        start = len(self.image_paths)
        self.image_paths += paths
        self.image_labels += [self.num_places] * len(paths)
        self.place_images.append(np.arange(start, start + len(paths)))
        self.place_keys.append(key)
        self.place_city.append(city_number)
        statistics = self.statistics[self.cities[city_number]]
        statistics.kept_places += 1
        statistics.kept_images += len(paths)

    def to_json(self) -> dict:
        names = ("cities", "image_paths", "image_labels", "place_keys", "place_city", "source")
        return {"root": str(self.root)} | {name: getattr(self, name) for name in names}

    @classmethod
    def from_json(cls, values: dict) -> "PlacesIndex":
        index = cls(**values | {"root": Path(values["root"])})
        labels = np.asarray(index.image_labels)
        index.place_images = np.split(np.argsort(labels, kind="stable"), np.cumsum(np.bincount(labels))[:-1])
        return index


def file_key(name: str, city_id: str) -> tuple[int, int, int, str] | None:
    stem, suffix = os.path.splitext(name)
    if suffix.lower() not in IMAGE_SUFFIXES or not stem.startswith(city_id + "_"):
        return None
    parts = stem[len(city_id) + 1 :].split("_", 6)
    if len(parts) != 7 or not all(part.isdigit() for part in parts[:3]):
        return None
    return int(parts[0]), int(parts[1]), int(parts[2]), parts[6]


def read_places_manifest(path: Path) -> tuple[Path, list]:
    """The resolved image root and the raw place entries of a places.json manifest."""
    values = json.loads(path.read_text())
    if not isinstance(values, dict) or values.get("format") != PLACES_MANIFEST_FORMAT:
        raise ValueError(f"{path} is not a {PLACES_MANIFEST_FORMAT} places manifest")
    image_root = Path(values.get("image_root", "."))
    places = values.get("places")
    if not isinstance(places, list):
        raise ValueError(f"{path}: places must be a list")
    return (image_root if image_root.is_absolute() else path.parent / image_root).resolve(), places


def load_place_manifest(
    path: Path | str, cities: list[str] | None = None, min_images_per_place: int = 4
) -> PlacesIndex:
    """Read a places.json manifest (format vggtmu_salad_places_v1) into a PlacesIndex."""
    path = Path(path)
    root, raw_places = read_places_manifest(path)
    parsed = []
    seen_keys = set()
    for entry in raw_places:
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: each place must be an object")
        key, city, images = entry.get("key"), entry.get("city"), entry.get("images")
        if not isinstance(key, str) or not key:
            raise ValueError(f"{path}: every place needs a non-empty string key")
        if key in seen_keys:
            raise ValueError(f"{path}: duplicate place key {key!r}")
        if not isinstance(city, str) or not city:
            raise ValueError(f"{path}: place {key!r} needs a non-empty string city")
        if not isinstance(images, list) or not all(isinstance(image, str) and image for image in images):
            raise ValueError(f"{path}: place {key!r} needs a list of non-empty image paths")
        normalized = []
        for image in images:
            image_path = PurePosixPath(image)
            if image_path.is_absolute() or ".." in image_path.parts:
                raise ValueError(f"{path}: image path {image!r} must be relative to image_root without ..")
            normalized.append(str(image_path))
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"{path}: place {key!r} lists an image more than once")
        seen_keys.add(key)
        parsed.append((key, city, normalized))

    selected_cities = list(cities) if cities is not None else sorted({city for _, city, _ in parsed})
    city_numbers = {city: number for number, city in enumerate(selected_cities)}
    index = PlacesIndex(root=root, cities=selected_cities, source="manifest")
    index.statistics = {city: CityStatistics() for city in selected_cities}
    for key, city, images in parsed:
        if city not in city_numbers:
            continue
        statistics = index.statistics[city]
        statistics.places += 1
        if len(images) < min_images_per_place:
            continue
        index.add_place(key, city_numbers[city], images)
    return index


def _log_places(path: Path, places: list[dict]) -> None:
    counts, images = Counter(), Counter()
    for place in places:
        counts[place["city"]] += 1
        images[place["city"]] += len(place["images"])
    logger.info(
        "wrote %s: %d places, %d images\n%s",
        path,
        len(places),
        sum(images.values()),
        "\n".join(f"{city:<16}{counts[city]:>8} places{images[city]:>9} images" for city in sorted(counts)),
    )


def write_places_manifest(output_dir: Path, data_root: Path, places: list[dict]) -> Path:
    """Relative image_root, so the manifest loads wherever data root and output keep their relative position."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / PLACES_MANIFEST_NAME
    image_root = os.path.relpath(data_root.resolve(), output_dir.resolve())
    manifest = {"format": PLACES_MANIFEST_FORMAT, "image_root": image_root, "places": places}
    path.write_text(json.dumps(manifest, indent=1))
    _log_places(path, places)
    return path


def build_index(root: Path | str, cities: list[str] | None = None, min_images_per_place: int = 4) -> PlacesIndex:
    """Build the places index from a places.json manifest (file or folder holding it) or a GSV-Cities folder."""
    root = Path(root)
    if root.is_file():
        return load_place_manifest(root, cities, min_images_per_place)
    if (root / PLACES_MANIFEST_NAME).is_file():
        return load_place_manifest(root / PLACES_MANIFEST_NAME, cities, min_images_per_place)
    frames_dir = root / "Dataframes"
    if not frames_dir.is_dir() or not (root / "Images").is_dir():
        raise FileNotFoundError(f"{root} has no places.json, Dataframes/ or Images/")
    cities = cities or sorted(path.stem for path in frames_dir.glob("*.csv"))
    index = PlacesIndex(root=root, cities=list(cities))
    for city_number, city in enumerate(cities):
        with open(frames_dir / f"{city}.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        statistics = index.statistics.setdefault(city, CityStatistics(csv_rows=len(rows)))
        if not rows:
            continue
        city_id = rows[0]["city_id"]
        image_dir = next((d for d in (root / "Images" / city_id, root / "Images" / city) if d.is_dir()), None)
        files = {}
        if image_dir is not None:
            for entry in os.scandir(image_dir):
                key = file_key(entry.name, city_id)
                if key is not None:
                    files[key] = f"{image_dir.relative_to(root)}/{entry.name}"
        places: dict[int, list[str]] = {}
        for row in rows:
            key = (int(row["place_id"]), int(row["year"]), int(row["month"]), row["panoid"])
            path = files.pop(key, None)
            if path is None:
                statistics.missing_files += 1
                if len(index.missing_examples) < 20:
                    index.missing_examples.append(f"{city}: {'_'.join(map(str, key))}")
                continue
            places.setdefault(key[0], []).append(path)
        statistics.unmatched_files = len(files)
        statistics.places = len(places)
        for place_id in sorted(places):
            paths = sorted(places[place_id])
            if len(paths) < min_images_per_place:
                continue
            index.add_place(f"{city}:{place_id}", city_number, paths)
    return index


def log_statistics(index: PlacesIndex) -> None:
    if index.source == "manifest":
        lines = [f"{'city':<16}{'places':>8}{'kept':>8}{'images':>9}"]
        for city, statistics in index.statistics.items():
            lines.append(f"{city:<16}{statistics.places:>8}{statistics.kept_places:>8}{statistics.kept_images:>9}")
        title = "Places manifest statistics"
    else:
        lines = [f"{'city':<16}{'csv rows':>10}{'missing':>9}{'unmatched':>11}{'places':>8}{'kept':>8}{'images':>9}"]
        for city, statistics in index.statistics.items():
            lines.append(
                f"{city:<16}{statistics.csv_rows:>10}{statistics.missing_files:>9}{statistics.unmatched_files:>11}"
                f"{statistics.places:>8}{statistics.kept_places:>8}{statistics.kept_images:>9}"
            )
        title = "GSV-Cities statistics"
    sizes = Counter(len(images) for images in index.place_images)
    lines.append(f"{len(index.cities)} cities, {index.num_places} places, {len(index.image_paths)} images")
    lines.append("Images per place: " + ", ".join(f"{size}: {count}" for size, count in sorted(sizes.items())))
    logger.info("%s\n%s", title, "\n".join(lines))
    if index.missing_examples:
        logger.warning("CSV rows without an image file, e.g.:\n%s", "\n".join(index.missing_examples))


def split_places(index: PlacesIndex, num_val_places: int, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Train and validation place labels, disjoint, and the split's identifier ("<source>:all" without validation
    places).

    Validation places are those whose hash of (seed, place key) is lowest, so the split of a place does not depend on
    which other places are present.
    """
    if num_val_places == 0:
        return np.arange(index.num_places), np.zeros(0, dtype=np.int64), f"{index.source}:all"
    if num_val_places >= index.num_places:
        raise ValueError(f"internal_val_places ({num_val_places}) must be below the place count ({index.num_places})")

    def rank(key: str) -> str:
        return hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()

    order = sorted(range(index.num_places), key=lambda label: rank(index.place_keys[label]))
    val = np.sort(np.array(order[:num_val_places], dtype=np.int64))
    train = np.setdiff1d(np.arange(index.num_places), val)
    keys = "\n".join(sorted(index.place_keys[label] for label in val))
    split_id = f"{index.source}:{num_val_places}:{seed}:" + hashlib.sha256(keys.encode()).hexdigest()[:16]
    return train, val, split_id


@dataclass
class RetrievalSet:
    """Database and query images; positives[q] are the database indices showing query q's place."""

    name: str
    database: list[Path]
    queries: list[Path]
    positives: list[np.ndarray]


def internal_val_set(index: PlacesIndex, val_labels: np.ndarray) -> RetrievalSet:
    """Per held-out place, its first image as query and the others in the database: never the query itself."""
    database, queries, query_labels, database_labels = [], [], [], []
    for label in val_labels:
        paths = [index.root / index.image_paths[i] for i in index.place_images[label]]
        queries.append(paths[0])
        query_labels.append(label)
        database += paths[1:]
        database_labels += [label] * (len(paths) - 1)
    database_labels = np.array(database_labels)
    positives = [np.flatnonzero(database_labels == label) for label in query_labels]
    return RetrievalSet("internal_val", database, queries, positives)


def write_split_manifest(path: Path, index: PlacesIndex, val_labels: np.ndarray, split_id: str) -> None:
    val_set = internal_val_set(index, val_labels)
    manifest = {
        "split_id": split_id,
        "cities": index.cities,
        "val_places": [index.place_keys[label] for label in val_labels],
        "queries": [str(p.relative_to(index.root)) for p in val_set.queries],
        "database": [str(p.relative_to(index.root)) for p in val_set.database],
    }
    path.write_text(json.dumps(manifest, indent=1))


def parse_val_set(text: str) -> dict:
    """NAME:IMAGE_ROOT:GROUND_TRUTH_DIR -> the arguments of load_external_set."""
    name, image_root, ground_truth_dir = text.split(":", 2)
    return {"name": name, "image_root": image_root, "ground_truth_dir": ground_truth_dir}


def load_external_set(name: str, image_root: Path, ground_truth_dir: Path) -> RetrievalSet:
    """A validation set in the official SALAD evaluation format (its datasets/ folder): <name>_dbImages.npy,
    <name>_qImages.npy and <name>_gt.npy, or for MSLS <name>_qIdx.npy and <name>_pIdx.npy; names relative to
    image_root."""
    directory = Path(ground_truth_dir)
    database = np.load(directory / f"{name}_dbImages.npy")
    queries = np.load(directory / f"{name}_qImages.npy")
    if (directory / f"{name}_gt.npy").exists():
        positives = np.load(directory / f"{name}_gt.npy", allow_pickle=True)
    else:
        queries = queries[np.load(directory / f"{name}_qIdx.npy")]
        positives = np.load(directory / f"{name}_pIdx.npy", allow_pickle=True)
    if len(positives) != len(queries):
        raise ValueError(f"{name}: {len(queries)} queries but {len(positives)} ground-truth lists")
    root = Path(image_root)
    return RetrievalSet(
        name,
        [root / str(p) for p in database],
        [root / str(p) for p in queries],
        [np.asarray(p, dtype=np.int64) for p in positives],
    )


class PlaceBatchSampler(Sampler):
    """Batches of (epoch, place label): places shuffled within each city, cities in order, as official SALAD
    (shuffle_all=False), so most batches draw their negatives from one city. Reshuffled each epoch from the seed."""

    def __init__(self, labels: np.ndarray, place_city: list[int], places_per_batch: int, seed: int) -> None:
        self.labels, self.places_per_batch, self.seed, self.epoch = labels, places_per_batch, seed, 0
        cities = np.asarray(place_city)[labels]
        self.by_city = [labels[cities == city] for city in np.unique(cities)]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        random = np.random.default_rng([self.seed, self.epoch])
        order = np.concatenate([random.permutation(labels) for labels in self.by_city])
        for start in range(0, len(order), self.places_per_batch):
            yield [(self.epoch, int(label)) for label in order[start : start + self.places_per_batch]]

    def __len__(self) -> int:
        return math.ceil(len(self.labels) / self.places_per_batch)


def place_draw(seed: int, epoch: int, label: int, place_images: np.ndarray) -> tuple[np.random.Generator, np.ndarray]:
    """The generator and the order of a place's images for one draw, a function of (seed, epoch, label) only."""
    random = np.random.default_rng([seed, epoch, label])
    return random, random.permutation(place_images)


class PlacesDataset(Dataset):
    """dataset[(epoch, label)] -> (images_per_place, 3, H, W) uint8 of distinct random images of the place, and their
    labels. Deterministic in (seed, epoch, label) whatever the worker; unreadable images are replaced by other images
    of the place."""

    def __init__(self, index: PlacesIndex, config: TrainConfig, augment: bool = True) -> None:
        self.index, self.config = index, config
        self.augment = (
            T.RandAugment(
                config.randaugment_ops, config.randaugment_magnitude, interpolation=T.InterpolationMode.BILINEAR
            )
            if augment
            else None
        )

    def __len__(self) -> int:
        return self.index.num_places

    def __getitem__(self, item: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        epoch, label = item
        config = self.config
        random, order = place_draw(config.seed, epoch, label, self.index.place_images[label])
        images = []
        with torch.random.fork_rng(devices=[]):  # RandAugment draws from the global generator
            torch.manual_seed(int(random.integers(2**62)))
            for image_index in order:
                path = self.index.root / self.index.image_paths[image_index]
                try:
                    image = load_image(path, config.image_height, config.image_width, config.resize_mode)
                except ImageLoadError as error:
                    logger.warning("%s; using another image of the place", error)
                    continue
                image = torch.from_numpy(image)
                images.append(self.augment(image) if self.augment else image)
                if len(images) == config.images_per_place:
                    return torch.stack(images), torch.full((len(images),), label)
        raise ImageLoadError(f"Place {self.index.place_keys[label]} has too few readable images")


class ImageList(Dataset):
    """dataset[i] -> ((3, H, W) uint8, i) with deterministic preprocessing."""

    def __init__(self, paths: list[Path], config: TrainConfig) -> None:
        self.paths, self.config = paths, config

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        config = self.config
        image = load_image(self.paths[i], config.image_height, config.image_width, config.resize_mode)
        return torch.from_numpy(image), i
