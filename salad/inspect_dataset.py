"""Check a GSV-Cities folder or places manifest without training: per-city places and images, the training batches
the split gives, and with --verify-images (or --verify-sample N) whether the images decode.

Exits with status 1 if images fail to decode or no place is usable.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from common.logging_utils import configure_logging, get_logger

from .config import load_config
from .dataset import PlaceBatchSampler, build_index, log_statistics, split_places

logger = get_logger(__name__)


def readable(path: Path) -> bool:
    return cv2.imread(str(path)) is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-root", type=Path, required=True, help="GSV-Cities folder or places manifest (places.json)"
    )
    parser.add_argument("--config", type=Path, help="Training configuration (cities, places per batch, split)")
    parser.add_argument("--verify-images", action="store_true", help="Decode every image")
    parser.add_argument("--verify-sample", type=int, default=0, help="Decode this many random images")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--report", type=Path, help="Write the unreadable image paths here")
    args = parser.parse_args()
    config = load_config(args.config)

    index = build_index(args.data_root, config.cities, config.min_images_per_place)
    log_statistics(index)
    if index.num_places == 0:
        logger.error("No place has %d images", config.min_images_per_place)
        sys.exit(1)
    train, _, split_id = split_places(index, config.internal_val_places, config.seed)
    batches = len(PlaceBatchSampler(train, index.place_city, config.places_per_batch, config.seed))
    logger.info(
        "Split %s: %d train places, %d held out; %d batches of %d x %d images per epoch",
        split_id, len(train), index.num_places - len(train), batches, config.places_per_batch, config.images_per_place,
    )  # fmt: skip

    paths = [index.root / p for p in index.image_paths]
    if not args.verify_images:
        count = min(args.verify_sample, len(paths))
        paths = [paths[i] for i in np.random.default_rng(0).choice(len(paths), count, replace=False)]
    if paths and (args.verify_images or args.verify_sample):
        with ThreadPoolExecutor(args.workers) as pool:
            unreadable = [path for path, ok in zip(paths, pool.map(readable, paths, chunksize=64)) if not ok]
        logger.info("%d of %d images decode", len(paths) - len(unreadable), len(paths))
        if args.report:
            args.report.write_text("".join(f"{path}\n" for path in unreadable))
        if unreadable:
            logger.error("Unreadable images, e.g.:\n%s", "\n".join(map(str, unreadable[:20])))
            sys.exit(1)


if __name__ == "__main__":
    configure_logging()
    main()
