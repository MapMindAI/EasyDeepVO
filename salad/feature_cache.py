"""The on-disk cache of frozen encoder features (written by extract_features.py) and datasets reading it.

<cache>/meta.json (format, cache_key, dtype, sizes), images.json (GSVCitiesIndex.to_json), and per shard of
shard_size images shard_<i>_patch.npy (n, P, 768) and shard_<i>_class.npy (n, 768), fp16; the class file is
written last and marks the shard complete.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import TrainConfig
from .dataset import GSVCitiesIndex, place_draw

CACHE_FORMAT = "vggtmu_salad_features_v1"
EMBED_DIM = 768


def cache_key(config: TrainConfig, encoder_id: str) -> dict:
    """What the cached features depend on."""
    names = ("image_height", "image_width", "resize_mode", "min_images_per_place", "cities")
    return {"encoder_id": encoder_id} | {name: getattr(config, name) for name in names}


def cache_bytes(num_images: int, config: TrainConfig) -> int:
    return num_images * (config.num_patches + 1) * EMBED_DIM * 2


def shard_paths(directory: Path, shard: int) -> tuple[Path, Path]:
    return directory / f"shard_{shard:05d}_patch.npy", directory / f"shard_{shard:05d}_class.npy"


class FeatureCache:
    """The shards of a cache, memory-mapped on first use, and its GSV-Cities index."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.meta = json.loads((directory / "meta.json").read_text())
        if self.meta.get("format") != CACHE_FORMAT:
            raise ValueError(f"{directory} is not a {CACHE_FORMAT} feature cache")
        self.index = GSVCitiesIndex.from_json(json.loads((directory / "images.json").read_text()))
        self.shard_size = self.meta["shard_size"]
        self.shards: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def num_shards(self) -> int:
        return math.ceil(self.meta["num_images"] / self.shard_size)

    def check(self, config: TrainConfig, encoder_id: str) -> None:
        """Raise if the cache is incomplete or was not made with this encoder and preprocessing."""
        expected = cache_key(config, encoder_id)
        wrong = {key: (self.meta[key], value) for key, value in expected.items() if self.meta[key] != value}
        if wrong:
            raise ValueError(
                f"Feature cache {self.directory} does not match the configuration (cache, expected): {wrong}"
            )
        missing = [shard for shard in range(self.num_shards) if not shard_paths(self.directory, shard)[1].exists()]
        if missing:
            raise FileNotFoundError(
                f"Feature cache {self.directory} lacks shards {missing[:10]}: rerun extract_features"
            )

    def __getitem__(self, image_id: int) -> tuple[np.ndarray, np.ndarray]:
        shard, row = divmod(int(image_id), self.shard_size)
        if shard not in self.shards:
            self.shards[shard] = tuple(np.load(path, mmap_mode="r") for path in shard_paths(self.directory, shard))
        patch, class_token = self.shards[shard]
        return patch[row], class_token[row]


class CachedPlaces(Dataset):
    """dataset[(epoch, label)] -> (images_per_place, P, 768) patch and (images_per_place, 768) class tokens of
    distinct random images of the place, and their labels; place_draw as GSVCitiesPlaces."""

    def __init__(self, cache: FeatureCache, config: TrainConfig) -> None:
        self.cache, self.config = cache, config

    def __len__(self) -> int:
        return self.cache.index.num_places

    def __getitem__(self, item: tuple[int, int]):
        epoch, label = item
        _, order = place_draw(self.config.seed, epoch, label, self.cache.index.place_images[label])
        patches, class_tokens = zip(*(self.cache[i] for i in order[: self.config.images_per_place]))
        return (
            torch.from_numpy(np.stack(patches)),
            torch.from_numpy(np.stack(class_tokens)),
            torch.full((len(patches),), label),
        )


class CachedImages(Dataset):
    """dataset[i] -> (P, 768) patch and 768 class tokens of image_ids[i]."""

    def __init__(self, cache: FeatureCache, image_ids: list[int]) -> None:
        self.cache, self.image_ids = cache, image_ids

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, i: int):
        patch, class_token = self.cache[self.image_ids[i]]
        return torch.from_numpy(np.array(patch)), torch.from_numpy(np.array(class_token))
