"""Build SALAD places manifests and validation sets from the retrieval datasets under --data-root.

Writes one subfolder per dataset under --output-dir, each with places.json (format vggtmu_salad_places_v1,
image_root = --data-root relative to the manifest) and/or val_sets/:

- pittsburgh/places.json: 250k train split, (25 m spatial cell, yaw viewing direction) places; both pitch tilts.
- pittsburgh/val_sets/pitts30k_test_*.npy: 25 m ground truth from pitts30k_test.mat.
- msls/places.json: every train_val city but cph and sf, (25 m GPS cell, 45-degree heading) places, database + query.
- msls/val_sets/msls_val_*.npy: cph + sf (the cache lists equal the official val_db / val_query lists), positive
  within 25 m and 45 degrees of heading.
- vlp/val_sets/vlp_jmw2thfloor_*.npy: positives from JMW2thFloor/data.json.
- combined/: the Pittsburgh and MSLS places in one places.json, and every validation set.
"""

import argparse
import csv
import json
import os
import pickle
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.io as sio

from common.logging_utils import configure_logging, get_logger
from vggt_mu.run_vggt_mu_onnx import IMAGE_SUFFIXES

from .dataset import PLACES_MANIFEST_FORMAT

logger = get_logger(__name__)

MIN_IMAGES_PER_PLACE = 4
PITTSBURGH_CITY = "pittsburgh"
PITTSBURGH_CELL_SIZE = 25.0
PITTSBURGH_YAW_PATTERN = re.compile(r"_yaw(\d+)\.")
MSLS_VAL_CITIES = ["cph", "sf"]
MSLS_CELL_SIZE = 25.0
MSLS_HEADING_BIN_DEGREES = 45.0
MSLS_HEADING_BINS = 8
MSLS_POSITIVE_DISTANCE_METERS = 25.0
MSLS_POSITIVE_HEADING_DEGREES = 45.0


def _pittsburgh_places(data_root: Path) -> list[dict]:
    pittsburgh = data_root / "pittsburgh"
    meta = json.loads((pittsburgh / "meta_250k.json").read_text())
    splits = json.loads((pittsburgh / "splits_250k.json").read_text())
    identities, utm = meta["identities"], np.asarray(meta["utm"])
    indices = splits["db_train"] + splits["q_train"]
    cells = np.floor(utm[indices] / PITTSBURGH_CELL_SIZE).astype(int)

    groups: dict[tuple[int, int, int], list[str]] = {}
    for row, index in enumerate(indices):
        cell = (int(cells[row, 0]), int(cells[row, 1]))
        for relative in identities[index]:
            match = PITTSBURGH_YAW_PATTERN.search(os.path.basename(relative))
            if os.path.splitext(relative)[1].lower() not in IMAGE_SUFFIXES or match is None:
                continue
            groups.setdefault((*cell, int(match.group(1))), []).append(f"pittsburgh/{relative}")

    places = []
    for cell_x, cell_y, yaw in sorted(groups):
        images = sorted(set(groups[(cell_x, cell_y, yaw)]))
        if len(images) < MIN_IMAGES_PER_PLACE:
            continue
        places.append(
            {
                "key": f"{PITTSBURGH_CITY}:cell_{cell_x}_{cell_y}:yaw{yaw}",
                "city": PITTSBURGH_CITY,
                "images": images,
            }
        )
    return places


def _msls_metadata(city_root: Path, kind: str) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    positions, headings = {}, {}
    with open(city_root / kind / "postprocessed.csv", newline="") as f:
        for row in csv.DictReader(f):
            positions[row["key"]] = (float(row["easting"]), float(row["northing"]))
    with open(city_root / kind / "raw.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["ca"] not in ("", "NA"):
                headings[row["key"]] = float(row["ca"])
    return positions, headings


def _msls_paths(city_root: Path, kind: str) -> list[str]:
    with open(city_root / "cache" / f"{kind}.pickle", "rb") as f:
        return [str(path) for path in pickle.load(f)]


def _msls_records(data_root: Path, city: str, include_query: bool) -> list[tuple[str, float, float, float]]:
    city_root = data_root / "MSLS" / "train_val" / city
    records = []
    for kind in ["database", "query"] if include_query else ["database"]:
        positions, headings = _msls_metadata(city_root, kind)
        for relative in _msls_paths(city_root, kind):
            key = os.path.splitext(os.path.basename(relative))[0]
            if key in positions and key in headings:
                easting, northing = positions[key]
                records.append((f"MSLS/{relative}", easting, northing, headings[key]))
    return records


def _msls_train_cities(data_root: Path) -> list[str]:
    train_val = data_root / "MSLS" / "train_val"
    return sorted(path.name for path in train_val.iterdir() if path.is_dir() and path.name not in MSLS_VAL_CITIES)


def _msls_places(data_root: Path) -> list[dict]:
    places = []
    for city in _msls_train_cities(data_root):
        groups: dict[tuple[int, int, int], list[str]] = {}
        for relative, easting, northing, heading in _msls_records(data_root, city, include_query=True):
            cell = (int(np.floor(easting / MSLS_CELL_SIZE)), int(np.floor(northing / MSLS_CELL_SIZE)))
            heading_bin = int(np.floor(heading / MSLS_HEADING_BIN_DEGREES)) % MSLS_HEADING_BINS
            groups.setdefault((*cell, heading_bin), []).append(relative)
        usable = sorted(key for key, images in groups.items() if len(set(images)) >= MIN_IMAGES_PER_PLACE)
        for cell_x, cell_y, heading_bin in usable:
            images = sorted(set(groups[(cell_x, cell_y, heading_bin)]))
            places.append(
                {
                    "key": f"msls:{city}:cell_{cell_x}_{cell_y}:heading{heading_bin}",
                    "city": city,
                    "images": images,
                }
            )
    return places


def _matlab_strings(values: np.ndarray) -> list[str]:
    return [str(x[0]) if isinstance(x, np.ndarray) else str(x) for x in values.ravel()]


def _write_salad_set(val_root: Path, name: str, database: list[str], queries: list[str], positives: list) -> None:
    val_root.mkdir(parents=True, exist_ok=True)
    np.save(val_root / f"{name}_dbImages.npy", np.asarray(database))
    np.save(val_root / f"{name}_qImages.npy", np.asarray(queries))
    ground_truth = np.empty(len(positives), dtype=object)
    for i, positive in enumerate(positives):
        ground_truth[i] = np.asarray(positive, dtype=np.int64)
    np.save(val_root / f"{name}_gt.npy", ground_truth, allow_pickle=True)
    logger.info(
        "%s: %d database, %d queries, %d positives",
        name,
        len(database),
        len(queries),
        sum(len(p) for p in positives),
    )


def prepare_pitts30k_test(data_root: Path, val_root: Path) -> None:
    mat = sio.loadmat(data_root / "pittsburgh" / "pitts30k_test.mat")["dbStruct"][0, 0]
    database = [f"images/db/{name}" for name in _matlab_strings(mat["dbImageFns"])]
    queries = [f"images/query/{name}" for name in _matlab_strings(mat["qImageFns"])]
    database_utm = np.asarray(mat["utmDb"], dtype=np.float64)
    query_utm = np.asarray(mat["utmQ"], dtype=np.float64)
    threshold = float(np.asarray(mat["posDistThr"]).ravel()[0])
    positives = []
    for i in range(len(queries)):
        distance2 = ((database_utm - query_utm[:, i : i + 1]) ** 2).sum(0)
        positives.append(np.flatnonzero(distance2 <= threshold**2))
    _write_salad_set(val_root, "pitts30k_test", database, queries, positives)


def prepare_msls_validation(data_root: Path, val_root: Path) -> None:
    database, queries, positives = [], [], []
    dropped = 0
    for city in MSLS_VAL_CITIES:
        city_root = data_root / "MSLS" / "train_val" / city
        offset = len(database)
        db_position, db_heading = _msls_metadata(city_root, "database")
        city_database = []
        for relative in _msls_paths(city_root, "database"):
            key = os.path.splitext(os.path.basename(relative))[0]
            if key in db_position and key in db_heading:
                city_database.append((relative, *db_position[key], db_heading[key]))
        database += [relative for relative, *_ in city_database]
        database_xy = np.array([[x, y] for _, x, y, _ in city_database])
        database_headings = np.array([heading for *_, heading in city_database])
        q_position, q_heading = _msls_metadata(city_root, "query")
        for relative in _msls_paths(city_root, "query"):
            key = os.path.splitext(os.path.basename(relative))[0]
            if key not in q_position or key not in q_heading:
                continue
            x, y = q_position[key]
            heading = q_heading[key]
            distance2 = ((database_xy - np.array([x, y])) ** 2).sum(1)
            heading_difference = np.abs((database_headings - heading + 180.0) % 360.0 - 180.0)
            matching = np.flatnonzero(
                (distance2 <= MSLS_POSITIVE_DISTANCE_METERS**2) & (heading_difference <= MSLS_POSITIVE_HEADING_DEGREES)
            )
            if len(matching):
                queries.append(relative)
                positives.append(matching + offset)
            else:
                dropped += 1
    if dropped:
        logger.warning("msls_val: dropped %d queries without a positive within 25 m and 45 degrees", dropped)
    _write_salad_set(val_root, "msls_val", database, queries, positives)


def prepare_vlp(data_root: Path, val_root: Path, name: str = "vlp_jmw2thfloor", dataset: str = "JMW2thFloor") -> None:
    data = json.loads((data_root / "vlp" / dataset / "data.json").read_text())
    database = [row[0] for row in data["sample_db"]]
    queries = [row[0] for row in data["sample_query"]]
    positives = [np.asarray(p, dtype=np.int64) for p in data["sample_pos"]]
    _write_salad_set(val_root, name, database, queries, positives)


def _log_places(path: Path, places: list[dict]) -> None:
    counts = Counter(place["city"] for place in places)
    images = Counter()
    for place in places:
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
    path = output_dir / "places.json"
    image_root = os.path.relpath(data_root.resolve(), output_dir.resolve())
    manifest = {"format": PLACES_MANIFEST_FORMAT, "image_root": image_root, "places": places}
    path.write_text(json.dumps(manifest, indent=1))
    _log_places(path, places)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Writes places.json and val_sets/ under it")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output_dir
    pittsburgh_places = _pittsburgh_places(args.data_root)
    write_places_manifest(output / "pittsburgh", args.data_root, pittsburgh_places)
    msls_places = _msls_places(args.data_root)
    write_places_manifest(output / "msls", args.data_root, msls_places)
    write_places_manifest(output / "combined", args.data_root, pittsburgh_places + msls_places)
    prepare_pitts30k_test(args.data_root, output / "pittsburgh" / "val_sets")
    prepare_msls_validation(args.data_root, output / "msls" / "val_sets")
    prepare_vlp(args.data_root, output / "vlp" / "val_sets")
    combined_val = output / "combined" / "val_sets"
    combined_val.mkdir(parents=True, exist_ok=True)
    for dataset in ("pittsburgh", "msls", "vlp"):
        for path in (output / dataset / "val_sets").glob("*.npy"):
            shutil.copy2(path, combined_val / path.name)


if __name__ == "__main__":
    configure_logging()
    main()
