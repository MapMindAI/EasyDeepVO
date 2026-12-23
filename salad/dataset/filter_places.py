"""Copy a places manifest without the cities matching --exclude-cities (shell patterns), e.g. to hold out the scenes
of a localization benchmark. Writes --output-dir/places.json with image_root rewritten relative to it; --output-dir
may be the manifest's own folder.
"""

import argparse
import fnmatch
from pathlib import Path

from common.logging_utils import configure_logging, get_logger

from .places import read_places_manifest, write_places_manifest

logger = get_logger(__name__)


def filter_places(places: list[dict], exclude_cities: list[str]) -> list[dict]:
    excluded = {
        place["city"] for place in places if any(fnmatch.fnmatch(place["city"], pattern) for pattern in exclude_cities)
    }
    unmatched = [pattern for pattern in exclude_cities if not any(fnmatch.fnmatch(city, pattern) for city in excluded)]
    if unmatched:
        raise ValueError(f"no city matches {unmatched}")
    logger.info("excluding %d cities:\n%s", len(excluded), "\n".join(sorted(excluded)))
    return [place for place in places if place["city"] not in excluded]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="places.json to read")
    parser.add_argument("--output-dir", type=Path, required=True, help="Writes places.json under it")
    parser.add_argument("--exclude-cities", nargs="+", required=True, help="City names or shell patterns")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_root, places = read_places_manifest(args.manifest)
    write_places_manifest(args.output_dir, image_root, filter_places(places, args.exclude_cities))


if __name__ == "__main__":
    configure_logging()
    main()
