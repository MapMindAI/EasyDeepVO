"""Extract the frozen VGGT-μ DINOv3 features of every training image once, for training without the encoder.

Writes the cache described in feature_cache.py: fp16 patch and class tokens in shards of --shard-size images, with
the encoder id and preprocessing in meta.json. Shards already written are skipped, so an interrupted run resumes.

Cached features use the deterministic validation preprocessing: training from them gets no RandAugment and sees the
same pixels for an image every epoch (only which images represent a place changes), so it is not the official recipe.
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch

from common.logging_utils import configure_logging, get_logger

from ..config import load_config
from ..model.checkpoint import load_vggtmu
from ..model.encoder import SharedEncoder, encoder_identifier
from ..retrieval import image_features
from .feature_cache import CACHE_FORMAT, EMBEDDING_DIM, cache_bytes, cache_key, shard_paths
from .places import build_index, log_statistics

logger = get_logger(__name__)


class ShardWriter:
    """One shard's two arrays, written in place through memory maps and renamed into the cache when full."""

    def __init__(self, directory: Path, shard: int, size: int, num_patches: int) -> None:
        self.paths = shard_paths(directory, shard)
        self.temporary = [path.with_suffix(".tmp.npy") for path in self.paths]
        shapes = ((size, num_patches, EMBEDDING_DIM), (size, EMBEDDING_DIM))
        self.arrays = [np.lib.format.open_memmap(p, "w+", np.float16, s) for p, s in zip(self.temporary, shapes)]
        self.size = size

    def close(self) -> None:
        for array, temporary, path in zip(self.arrays, self.temporary, self.paths):  # the class file last
            array.flush()
            temporary.rename(path)
        self.arrays = []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--data-root", type=Path, required=True, help="GSV-Cities folder or places manifest (places.json)"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=4096, help="Images per shard (~1.4 GB at 256x224)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--dry-run", action="store_true", help="Only print the dataset and the disk space needed")
    args = parser.parse_args()
    config = load_config(args.config, num_workers=args.num_workers)

    index = build_index(args.data_root, config.cities, config.min_images_per_place)
    log_statistics(index)
    num_images = len(index.image_paths)
    needed = cache_bytes(num_images, config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(args.output_dir).free
    logger.info(
        "%d images at %dx%d: %.1f GB of fp16 features (%.1f GB free in %s)",
        num_images, config.image_height, config.image_width, needed / 1e9, free / 1e9, args.output_dir,
    )  # fmt: skip
    if args.dry_run:
        return
    if needed > free:
        raise OSError(f"Need {needed / 1e9:.1f} GB in {args.output_dir}, {free / 1e9:.1f} GB free")

    device = torch.device(args.device)
    model = load_vggtmu()
    encoder_id = encoder_identifier(model)
    meta = {"format": CACHE_FORMAT, **cache_key(config, encoder_id), "dtype": "float16"}
    meta |= {"num_images": num_images, "num_patches": config.num_patches, "shard_size": args.shard_size}
    images = index.to_json()
    meta_path, images_path = args.output_dir / "meta.json", args.output_dir / "images.json"
    if meta_path.exists() and (
        json.loads(meta_path.read_text()) != meta or json.loads(images_path.read_text()) != images
    ):
        raise ValueError(f"{args.output_dir} holds a different cache; use an empty --output-dir")
    meta_path.write_text(json.dumps(meta, indent=1))
    images_path.write_text(json.dumps(images))

    num_shards = math.ceil(num_images / args.shard_size)
    pending = [shard for shard in range(num_shards) if not shard_paths(args.output_dir, shard)[1].exists()]
    image_ids = [
        image_id
        for shard in pending
        for image_id in range(shard * args.shard_size, min((shard + 1) * args.shard_size, num_images))
    ]
    logger.info("%d of %d shards to extract", len(pending), num_shards)
    encoder = SharedEncoder(model).to(device)
    paths = [index.root / index.image_paths[i] for i in image_ids]
    position, writer = 0, None
    for features in image_features(encoder, config, device, paths, None):
        patch_tokens, class_token = features.patch_tokens.half(), features.class_token.half()
        if not (torch.isfinite(patch_tokens).all() and torch.isfinite(class_token).all()):
            raise FloatingPointError(f"Features out of the fp16 range near image {image_ids[position]}")
        patch_tokens, class_token = patch_tokens.cpu().numpy(), class_token.cpu().numpy()
        start = 0
        while start < len(patch_tokens):
            shard, row = divmod(image_ids[position], args.shard_size)
            if writer is None:
                size = min(args.shard_size, num_images - shard * args.shard_size)
                writer = ShardWriter(args.output_dir, shard, size, config.num_patches)
            count = min(len(patch_tokens) - start, writer.size - row)
            writer.arrays[0][row : row + count] = patch_tokens[start : start + count]
            writer.arrays[1][row : row + count] = class_token[start : start + count]
            start, position = start + count, position + count
            if row + count == writer.size:
                writer.close()
                writer = None
                logger.info("Shard %d / %d", shard + 1, num_shards)


if __name__ == "__main__":
    configure_logging()
    main()
