import json

import pytest

from salad.dataset.filter_places import filter_places
from salad.dataset.places import load_place_manifest, write_places_manifest


def place(city: str, number: int) -> dict:
    return {"key": f"{city}:{number}", "city": city, "images": [f"{city}/{number}_{i}.jpg" for i in range(4)]}


def test_filter_places_rewrites_image_root(tmp_path):
    places = [place("arsession/garden_day", 0), place("arsession/office", 1), place("pittsburgh", 2)]
    data_root = tmp_path / "data"
    original = write_places_manifest(tmp_path / "manifests" / "all", data_root, places)
    image_root = original.parent / json.loads(original.read_text())["image_root"]
    kept = filter_places(places, ["arsession/garden_*", "arsession/office"])
    index = load_place_manifest(write_places_manifest(tmp_path / "held_out", image_root, kept))
    assert index.place_keys == ["pittsburgh:2"] and index.root == data_root.resolve()
    with pytest.raises(ValueError, match="no city matches"):
        filter_places(places, ["missing"])
