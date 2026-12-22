# Salad places manifest example

A tiny synthetic dataset in the `places.json` format (`vggtmu_salad_places_v1`, see
[docs/salad_dataset_format.md](../../docs/salad_dataset_format.md)): 2 cities, 4 places, 4 images of 64x48 per place.

```
places.json         manifest (image_root ".", 4 places)
config.yaml         small TrainConfig for this example
images/             synthetic images referenced by the manifest
```

Inspect the dataset and verify every image decodes:

```bash
PYTHONPATH=/path/to/vggt-mu/src:$PWD \
python -m salad.dataset.inspect_dataset --config examples/salad_places/config.yaml \
    --data-root examples/salad_places --verify-images
```

Smoke-train the SALAD head on it (needs VGGT-μ weights; CPU works for this tiny example):

```bash
PYTHONPATH=/path/to/vggt-mu/src:$PWD \
python -m salad.train --config examples/salad_places/config.yaml \
    --data-root examples/salad_places --output-dir output/salad/example --device cpu
```

Load the manifest directly with the dataloader:

```python
from salad.config import load_config
from salad.dataset.places import PlacesDataset, build_index

config = load_config("examples/salad_places/config.yaml")
index = build_index("examples/salad_places/places.json")
images, labels = PlacesDataset(index, config, augment=False)[(1, 0)]
print(index.cities, index.place_keys, images.shape, labels.tolist())
```
