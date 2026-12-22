import csv
import json

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from vggt_mu.run_vggt_mu_onnx import center_crop_resize
from salad.config import TrainConfig
from salad.dataset.places import (
    PLACES_MANIFEST_FORMAT,
    PlaceBatchSampler,
    PlacesDataset,
    PlacesIndex,
    build_index,
    internal_val_set,
    load_external_set,
    load_image,
    load_place_manifest,
    split_places,
    write_split_manifest,
)

# (city csv name, city_id, {place_id: image count}); place 7 exists in both cities.
CITIES = [("Boston", "Boston", {7: 4, 8: 6, 9: 3, 10: 5}), ("PRS", "PRS", {7: 5, 11: 4, 12: 4})]
CONFIG = TrainConfig(image_height=32, image_width=48, head={"num_clusters": 2}, places_per_batch=2)


@pytest.fixture(scope="module")
def gsv_root(tmp_path_factory):
    """A tiny GSV-Cities copy: one solid colour per image, a missing file, an unreadable one and a .JPG."""
    root = tmp_path_factory.mktemp("GSV-Cities")
    (root / "Dataframes").mkdir()
    colour = 0
    for city, city_id, places in CITIES:
        (root / "Images" / city_id).mkdir(parents=True)
        rows = []
        for place_id, count in places.items():
            for i in range(count):
                panoid = f"pano_{city_id}{place_id}x{i}"  # an underscore, as real panoids can have
                row = dict(place_id=place_id, year=2015 + i, month=i + 1, northdeg=90, city_id=city_id)
                row |= dict(lat=42.123456789 + i, lon=-71.5, panoid=panoid)
                rows.append(row)
                name = f"{city_id}_{place_id:07d}_{row['year']:04d}_{row['month']:02d}_090_{row['lat']}_-71.5_{panoid}"
                colour += 1
                image = np.full((60, 80, 3), colour % 256, np.uint8)
                image[0, 0] = colour // 256
                suffix = ".JPG" if (city, place_id, i) == ("PRS", 11, 0) else ".jpg"
                if (city, place_id, i) == ("Boston", 10, 4):
                    continue  # missing file
                if (city, place_id, i) == ("Boston", 8, 0):
                    (root / "Images" / city_id / f"{name}{suffix}").write_bytes(b"not a jpeg")
                    continue
                cv2.imwrite(str(root / "Images" / city_id / f"{name}{suffix}"), image)
        with open(root / "Dataframes" / f"{city}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (root / "Images" / "PRS" / "PRS_0000099_2020_01_000_1.0_2.0_orphan.jpg").write_bytes(b"x")
    return root


def test_index_counts_labels_and_missing_files(gsv_root):
    index = build_index(gsv_root, min_images_per_place=4)
    boston, paris = index.statistics["Boston"], index.statistics["PRS"]
    assert (boston.csv_rows, boston.missing_files, boston.places, boston.kept_places) == (18, 1, 4, 3)
    assert (paris.csv_rows, paris.missing_files, paris.unmatched_files, paris.kept_places) == (13, 0, 1, 3)
    assert index.place_keys == ["Boston:7", "Boston:8", "Boston:10", "PRS:7", "PRS:11", "PRS:12"]
    assert [len(images) for images in index.place_images] == [4, 6, 4, 5, 4, 4]
    for label, images in enumerate(index.place_images):
        assert all(index.image_labels[i] == label for i in images)
    assert any(path.endswith(".JPG") for path in index.image_paths)


def test_index_json_round_trip(gsv_root):
    index = build_index(gsv_root)
    loaded = PlacesIndex.from_json(json.loads(json.dumps(index.to_json())))
    assert loaded.root == index.root and loaded.place_keys == index.place_keys
    assert all(np.array_equal(a, b) for a, b in zip(loaded.place_images, index.place_images))


def test_sampler_batches_distinct_places_in_city_order_and_reshuffles(gsv_root):
    index = build_index(gsv_root)
    sampler = PlaceBatchSampler(np.arange(index.num_places), index.place_city, 2, seed=3)
    sampler.set_epoch(1)
    first = list(sampler)
    labels = [label for batch in first for _, label in batch]
    assert sorted(labels) == list(range(index.num_places)) and len(first) == len(sampler) == 3
    assert [index.place_city[label] for label in labels] == sorted(index.place_city[label] for label in labels)
    assert all(len({label for _, label in batch}) == len(batch) for batch in first)
    assert first == list(sampler)
    orders = set()
    for epoch in range(8):
        sampler.set_epoch(epoch)
        orders.add(tuple(label for batch in sampler for _, label in batch))
    assert len(orders) > 1


def test_place_items_have_distinct_images_and_correct_labels(gsv_root):
    index = build_index(gsv_root)
    dataset = PlacesDataset(index, CONFIG, augment=False)
    for label in range(index.num_places):
        images, labels = dataset[(1, label)]
        assert images.shape == (4, 3, 32, 48) and images.dtype == torch.uint8
        assert labels.tolist() == [label] * 4
        colours = {(int(image[0, 16, 24]), int(image[0, 0, 0])) for image in images}
        assert len(colours) == 4, "images of a place must be distinct"
    torch.testing.assert_close(dataset[(1, 0)][0], dataset[(1, 0)][0])


def test_augmented_items_are_deterministic_and_leave_global_rng(gsv_root):
    dataset = PlacesDataset(build_index(gsv_root), CONFIG, augment=True)
    torch.manual_seed(0)
    expected_next = torch.rand(1)
    torch.manual_seed(0)
    first = dataset[(2, 1)][0]
    assert torch.equal(torch.rand(1), expected_next)
    assert torch.equal(first, dataset[(2, 1)][0])


def test_unreadable_image_is_replaced(gsv_root):
    index = build_index(gsv_root)
    label = index.place_keys.index("Boston:8")
    dataset = PlacesDataset(index, CONFIG, augment=False)
    for epoch in range(6):
        assert dataset[(epoch, label)][0].shape[0] == 4


def test_split_is_place_disjoint_and_queries_have_other_positives(gsv_root, tmp_path):
    index = build_index(gsv_root)
    train, val, split_id = split_places(index, 2, seed=5)
    assert len(val) == 2 and not set(train) & set(val) and len(train) + len(val) == index.num_places
    assert split_places(index, 2, seed=5)[2] == split_id != split_places(index, 2, seed=6)[2]
    val_set = internal_val_set(index, val)
    assert len(val_set.queries) == 2 and not set(val_set.queries) & set(val_set.database)
    for query, positives in zip(val_set.queries, val_set.positives):
        assert len(positives) >= 3
        assert all(val_set.database[i].parent == query.parent for i in positives)
    assert split_places(index, 0, seed=5)[2] == "gsv:all" and len(split_places(index, 0, seed=5)[1]) == 0
    write_split_manifest(tmp_path / "split.json", index, val, split_id)
    manifest = json.loads((tmp_path / "split.json").read_text())
    assert manifest["split_id"] == split_id and len(manifest["val_places"]) == 2


def test_center_crop_matches_easydeepvo(gsv_root):
    path = next((gsv_root / "Images" / "Boston").glob("*_0000007_*"))
    expected, _ = center_crop_resize(cv2.imread(str(path)), 48, 32)
    image = load_image(path, 32, 48, "center_crop")
    np.testing.assert_array_equal(image.astype(np.float32) / 255, expected)
    assert load_image(path, 32, 48, "stretch").shape == (3, 32, 48)


@pytest.mark.parametrize("kind", ["gt", "msls"])
def test_external_set_formats(tmp_path, kind):
    np.save(tmp_path / "set_dbImages.npy", np.array(["db/a.jpg", "db/b.jpg"]))
    if kind == "gt":
        np.save(tmp_path / "set_qImages.npy", np.array(["q/x.jpg"]))
        np.save(tmp_path / "set_gt.npy", np.array([np.array([1])], dtype=object), allow_pickle=True)
    else:
        np.save(tmp_path / "set_qImages.npy", np.array(["q/x.jpg", "q/y.jpg"]))
        np.save(tmp_path / "set_qIdx.npy", np.array([1]))
        np.save(tmp_path / "set_pIdx.npy", np.array([np.array([0, 1])], dtype=object), allow_pickle=True)
    retrieval_set = load_external_set("set", tmp_path / "images", tmp_path)
    assert retrieval_set.database[1] == tmp_path / "images" / "db/b.jpg"
    assert len(retrieval_set.queries) == len(retrieval_set.positives) == 1


def _write_manifest_dataset(tmp_path):
    images = tmp_path / "images"
    (images / "a").mkdir(parents=True)
    (images / "b").mkdir(parents=True)
    places = []
    colour = 0
    for city, key, count in [("a", "a:1", 4), ("a", "a:small", 2), ("b", "b:1", 4)]:
        paths = []
        for i in range(count):
            relative = f"{city}/{key.replace(':', '_')}_{i}.jpg"
            colour += 1
            image = np.full((60, 80, 3), colour, np.uint8)
            image[0, 0] = colour
            cv2.imwrite(str(images / relative), image)
            paths.append(relative)
        places.append({"key": key, "city": city, "images": paths})
    manifest_dir = tmp_path / "manifest"
    manifest_dir.mkdir()
    manifest = {"format": PLACES_MANIFEST_FORMAT, "image_root": "../images", "places": places}
    path = manifest_dir / "places.json"
    path.write_text(json.dumps(manifest))
    return manifest_dir, path, images


def test_places_manifest_index_and_dataloader(tmp_path):
    manifest_dir, path, images = _write_manifest_dataset(tmp_path)
    index = build_index(manifest_dir)
    assert index.source == "manifest" and index.root == images.resolve()
    assert index.cities == ["a", "b"] and index.place_keys == ["a:1", "b:1"]
    assert index.place_city == [0, 1]
    assert [len(items) for items in index.place_images] == [4, 4]
    assert index.statistics["a"].places == 2 and index.statistics["a"].kept_places == 1
    assert index.statistics["a"].kept_images == 4 and index.statistics["b"].kept_images == 4
    assert build_index(path).place_keys == index.place_keys
    assert build_index(str(manifest_dir)).place_keys == index.place_keys
    filtered = load_place_manifest(path, cities=["b"])
    assert filtered.cities == ["b"] and filtered.place_keys == ["b:1"]
    loaded = PlacesIndex.from_json(json.loads(json.dumps(index.to_json())))
    assert loaded.root == index.root and loaded.source == "manifest"
    assert loaded.place_keys == index.place_keys

    dataset = PlacesDataset(index, CONFIG, augment=False)
    for label in range(index.num_places):
        images_batch, labels = dataset[(1, label)]
        assert images_batch.shape == (4, 3, 32, 48) and labels.tolist() == [label] * 4
    sampler = PlaceBatchSampler(np.arange(index.num_places), index.place_city, 2, seed=1)
    batch = next(iter(DataLoader(dataset, batch_sampler=sampler, num_workers=0)))
    assert batch[0].shape == (2, 4, 3, 32, 48) and batch[1].shape == (2, 4)
    train, val, split_id = split_places(index, 1, seed=5)
    assert split_id.startswith("manifest:") and len(val) == 1 and len(train) == 1


def test_places_manifest_absolute_image_root(tmp_path):
    _, path, images = _write_manifest_dataset(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["image_root"] = str(images)
    path.write_text(json.dumps(manifest))
    assert load_place_manifest(path).root == images.resolve()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda manifest: manifest.update(format="other"),
        lambda manifest: manifest["places"].append(dict(manifest["places"][0])),
        lambda manifest: manifest["places"][0]["images"].append("/abs/image.jpg"),
        lambda manifest: manifest["places"][0]["images"].append("../escape.jpg"),
        lambda manifest: manifest["places"][0].update(city=""),
    ],
)
def test_places_manifest_rejects_invalid_files(tmp_path, mutate):
    _, path, _ = _write_manifest_dataset(tmp_path)
    manifest = json.loads(path.read_text())
    mutate(manifest)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_place_manifest(path)
