"""Build SALAD training and validation data from the retrieval datasets in /mnt/data/retrieval.

Writes a GSV-Cities-layout training folder (symlinked images, 20 m spatial-cell places from the Pittsburgh 250k train
split plus 60 m cell places from MSLS train_val cities) and SALAD-format validation sets (Pitts30k test, MSLS
validation cities, VLP JMW2thFloor).
"""

import argparse
import csv
import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.io as sio

from common.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")
PITTSBURGH_CITY_ID = "pitt"
PITTSBURGH_CELL_SIZE = 20.0
MSLS_TRAIN_CITIES = ["amsterdam", "boston", "cph", "goa", "manila", "paris", "sf", "trondheim"]
MSLS_VAL_CITIES = ["amman", "london", "nairobi", "zurich"]
MSLS_CELL_SIZE = 60.0
MSLS_MAX_PLACES = 150
CSV_FIELDS = ["place_id", "year", "month", "northdeg", "city_id", "lat", "lon", "panoid"]


def _existing(path: Path) -> bool:
    return path.is_file()


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _link_images(links: list[tuple[Path, Path]], rows: list[dict]) -> list[dict]:
    with ThreadPoolExecutor(48) as pool:
        present = list(pool.map(_existing, [source for source, _ in links]))
    kept = []
    for row, (source, target), ok in zip(rows, links, present):
        if not ok:
            continue
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(source)
        kept.append(row)
    return kept


def _image_row(place_id: int, city_id: str, panoid: str) -> dict:
    return {
        "place_id": place_id,
        "year": 2020,
        "month": 1,
        "northdeg": 0,
        "city_id": city_id,
        "lat": 0.0,
        "lon": 0.0,
        "panoid": panoid,
    }


def prepare_pittsburgh_train(data_root: Path, gsv_root: Path) -> None:
    pittsburgh = data_root / "pittsburgh"
    meta = json.loads((pittsburgh / "meta_250k.json").read_text())
    splits = json.loads((pittsburgh / "splits_250k.json").read_text())
    identities, utm = meta["identities"], np.asarray(meta["utm"])
    indices = splits["db_train"] + splits["q_train"]
    cells = np.floor(utm[indices] / PITTSBURGH_CELL_SIZE).astype(int)
    groups: dict[tuple[int, int], list[int]] = {}
    for row, index in enumerate(indices):
        groups.setdefault((int(cells[row, 0]), int(cells[row, 1])), []).append(index)

    image_dir = gsv_root / "Images" / PITTSBURGH_CITY_ID
    image_dir.mkdir(parents=True, exist_ok=True)
    rows, links, place_id = [], [], 0
    for cell in sorted(groups):
        paths = [
            relative
            for identity in groups[cell]
            for relative in identities[identity]
            if relative.lower().endswith(IMAGE_SUFFIXES)
        ]
        if len(paths) < 4:
            continue
        for n, relative in enumerate(paths):
            panoid = f"i{place_id}x{n}"
            name = f"{PITTSBURGH_CITY_ID}_{place_id:07d}_2020_01_000_0.0_0.0_{panoid}.jpg"
            links.append((pittsburgh / relative, image_dir / name))
            rows.append(_image_row(place_id, PITTSBURGH_CITY_ID, panoid))
        place_id += 1
    kept = _link_images(links, rows)
    frames = gsv_root / "Dataframes"
    frames.mkdir(parents=True, exist_ok=True)
    _write_csv(frames / f"{PITTSBURGH_CITY_ID}.csv", kept)
    logger.info("pittsburgh train: %d places, %d images", place_id, len(kept))


def prepare_msls_train(data_root: Path, gsv_root: Path, seed: int = 42) -> None:
    root = data_root / "MSLS"
    rng = np.random.default_rng(seed)
    frames = gsv_root / "Dataframes"
    frames.mkdir(parents=True, exist_ok=True)
    for city in MSLS_TRAIN_CITIES:
        city_id = f"msls{city}"
        with open(root / "train_val" / city / "cache" / "database.pickle", "rb") as f:
            database = [str(p) for p in pickle.load(f)]
        meta = {}
        with open(root / "train_val" / city / "database" / "postprocessed.csv", newline="") as f:
            for row in csv.DictReader(f):
                meta[row["key"]] = (float(row["easting"]), float(row["northing"]))
        cells: dict[tuple[int, int], list[str]] = {}
        for relative in database:
            key = os.path.splitext(os.path.basename(relative))[0]
            if key not in meta:
                continue
            cell = (int(np.floor(meta[key][0] / MSLS_CELL_SIZE)), int(np.floor(meta[key][1] / MSLS_CELL_SIZE)))
            cells.setdefault(cell, []).append(relative)
        usable = sorted(cell for cell, images in cells.items() if len(images) >= 4)
        if len(usable) > MSLS_MAX_PLACES:
            usable = [usable[i] for i in sorted(rng.choice(len(usable), MSLS_MAX_PLACES, replace=False))]
        image_dir = gsv_root / "Images" / city_id
        image_dir.mkdir(parents=True, exist_ok=True)
        rows, links = [], []
        for place_id, cell in enumerate(usable):
            for n, relative in enumerate(sorted(cells[cell])):
                panoid = f"i{place_id}x{n}"
                name = f"{city_id}_{place_id:07d}_2020_01_000_0.0_0.0_{panoid}.jpg"
                links.append((root / relative, image_dir / name))
                rows.append(_image_row(place_id, city_id, panoid))
        kept = _link_images(links, rows)
        _write_csv(frames / f"{city_id}.csv", kept)
        logger.info("msls %s: %d places, %d images", city, len(usable), len(kept))


def _matlab_strings(values: np.ndarray) -> list[str]:
    return [str(x[0]) if isinstance(x, np.ndarray) else str(x) for x in values.ravel()]


def _write_salad_set(
    val_root: Path, name: str, database: list[str], queries: list[str], positives: list
) -> None:
    directory = val_root / name
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / f"{name}_dbImages.npy", np.asarray(database))
    np.save(directory / f"{name}_qImages.npy", np.asarray(queries))
    ground_truth = np.empty(len(positives), dtype=object)
    for i, positive in enumerate(positives):
        ground_truth[i] = np.asarray(positive, dtype=np.int64)
    np.save(directory / f"{name}_gt.npy", ground_truth, allow_pickle=True)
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
    for city in MSLS_VAL_CITIES:
        cache = data_root / "MSLS" / "train_val" / city / "cache"
        with open(cache / "database.pickle", "rb") as f:
            city_database = [str(p) for p in pickle.load(f)]
        with open(cache / "query.pickle", "rb") as f:
            city_queries = [str(p) for p in pickle.load(f)]
        with open(cache / "query_postive.pickle", "rb") as f:
            city_positives = pickle.load(f)
        offset = len(database)
        database += city_database
        queries += city_queries
        positives += [np.asarray(p, dtype=np.int64) + offset for p in city_positives]
    _write_salad_set(val_root, "msls_val", database, queries, positives)


def prepare_vlp(data_root: Path, val_root: Path, name: str = "vlp_jmw2thfloor", dataset: str = "JMW2thFloor") -> None:
    data = json.loads((data_root / "vlp" / dataset / "data.json").read_text())
    database = [row[0] for row in data["sample_db"]]
    queries = [row[0] for row in data["sample_query"]]
    positives = [np.asarray(p, dtype=np.int64) for p in data["sample_pos"]]
    _write_salad_set(val_root, name, database, queries, positives)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/data/retrieval"))
    parser.add_argument("--output-dir", type=Path, required=True, help="Writes gsv/ and val_sets/ under it")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gsv_root = args.output_dir / "gsv"
    val_root = args.output_dir / "val_sets"
    prepare_pittsburgh_train(args.data_root, gsv_root)
    prepare_msls_train(args.data_root, gsv_root)
    prepare_pitts30k_test(args.data_root, val_root)
    prepare_msls_validation(args.data_root, val_root)
    prepare_vlp(args.data_root, val_root)


if __name__ == "__main__":
    configure_logging()
    main()
