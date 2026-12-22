# SALAD places manifest format

Training data for the SALAD head is a list of places, each with a set of images. The format is a JSON manifest named
`places.json` (or any `.json` path passed directly), versioned as `vggtmu_salad_places_v1`.

## Layout

Datasets are stored one per subfolder, so adding a dataset is adding a sibling folder:

```
<datasets-root>/
├── pittsburgh/
│   ├── places.json                  training manifest for this dataset
│   └── val_sets/                    flat directory; files are prefixed by set name
│       ├── pitts30k_test_dbImages.npy
│       ├── pitts30k_test_qImages.npy
│       └── pitts30k_test_gt.npy
├── msls/
│   ├── places.json
│   └── val_sets/
│       └── msls_val_*.npy
├── vlp/
│   └── val_sets/
│       └── vlp_jmw2thfloor_*.npy
└── combined/                        Pittsburgh + MSLS places in one places.json, every validation set
```

A single dataset folder holds its manifest and validation sets; images can live inside it or wherever `image_root`
points:

```
<dataset>/
├── places.json            manifest
├── val_sets/              optional flat directory of SALAD-format validation files
└── images/...             optional; paths relative to image_root (or use an absolute image_root)
```

`python -m salad.dataset.prepare_retrieval --data-root <retrieval datasets> --output-dir <datasets-root>` writes this layout
from Pittsburgh, MSLS and VLP (see its docstring for how places are formed); its manifests store `image_root`
relative to the manifest. Each subfolder's `places.json` is passed directly as `--data-root`.
`python -m salad.dataset.prepare_colmap` writes a `places.json` (one city per scene) from COLMAP reconstructions. `python -m salad.dataset.filter_places` copies a manifest without the cities matching `--exclude-cities`, with `image_root` rewritten for its new folder.

`places.json`:

```json
{
  "format": "vggtmu_salad_places_v1",
  "image_root": "../images",
  "places": [
    {
      "key": "pittsburgh:cell_0123_45_yaw1",
      "city": "pittsburgh",
      "images": ["pitt/0001.jpg", "pitt/0002.jpg", "pitt/0003.jpg", "pitt/0004.jpg"]
    },
    {
      "key": "msls:amsterdam:cell_0456_78_h3",
      "city": "amsterdam",
      "images": ["msls/amsterdam/0001.jpg", "msls/amsterdam/0002.jpg", "msls/amsterdam/0003.jpg", "msls/amsterdam/0004.jpg"]
    }
  ]
}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `format` | yes | Must be `vggtmu_salad_places_v1` |
| `image_root` | no | Root for `images` paths; relative to the manifest's directory, or absolute. Default: the manifest's directory |
| `places` | yes | List of place objects |
| `places[].key` | yes | Unique non-empty string identifying the place (used by the validation split hash and `split_manifest.json`) |
| `places[].city` | yes | Non-empty city name; `PlaceBatchSampler` keeps cities in order and shuffles places within each city |
| `places[].images` | yes | Non-empty list of image paths relative to `image_root`; no absolute paths, no `..`, no duplicate path within a place |

Extra fields on a place are ignored, so coordinates or provenance can be stored alongside the required fields. Places
with fewer than `min_images_per_place` images (default 4, matching `TrainConfig`) are dropped by the loader. Place
labels are assigned densely in manifest order across cities; `cities` in `TrainConfig` optionally filters to selected
city names.

Symlinked image paths are supported: `image_root` may point at the directory holding the real images and the manifest
stays a single small JSON file.

## Loading in Python

`salad.dataset.places` provides the manifest index and the PyTorch dataset used by training:

```python
import numpy as np
from torch.utils.data import DataLoader
from salad.config import TrainConfig
from salad.dataset.places import PlaceBatchSampler, PlacesDataset, build_index, split_places

config = TrainConfig()
index = build_index("path/to/datasets/pittsburgh/places.json")  # or a folder containing places.json
train_labels, val_labels, split_id = split_places(index, config.internal_val_places, config.seed)
sampler = PlaceBatchSampler(train_labels, index.place_city, config.places_per_batch, config.seed)
dataset = PlacesDataset(index, config, augment=True)
loader = DataLoader(dataset, batch_sampler=sampler, num_workers=config.num_workers)
```

`build_index` auto-detects:

- a JSON file: loaded as a places manifest;
- a folder containing `places.json`: loaded as a places manifest;
- a folder with `Dataframes/` and `Images/`: the existing GSV-Cities layout.

`PlacesIndex` exposes `root` (resolved `image_root`), `cities`, `image_paths` (relative to `root`), `image_labels`,
`place_keys`, `place_city`, `place_images` (image indices per label) and `num_places`. `PlacesDataset[(epoch, label)]`
returns `(images_per_place, 3, H, W)` uint8 images and their labels, deterministic in `(seed, epoch, label)`;
unreadable images are replaced by another image of the place.

## Command-line use

The existing CLIs accept the manifest through `--data-root`:

```bash
python -m salad.dataset.inspect_dataset --data-root /path/to/datasets/pittsburgh/places.json \
    --config salad/configs/medium.yaml
python -m salad.train --config salad/configs/medium.yaml \
    --data-root /path/to/datasets/pittsburgh/places.json \
    --output-dir output/salad/medium --device cuda
python -m salad.dataset.extract_features --config salad/configs/medium.yaml \
    --data-root /path/to/datasets/pittsburgh/places.json --output-dir /data/salad_features
python -m salad.evaluate --checkpoint output/salad/medium/best_r1.pt \
    --data-root /path/to/datasets/pittsburgh/places.json --output-dir output/salad/evaluation
```

To add another dataset, create a new sibling subfolder with its own `places.json` (and optional `val_sets/`) and pass
that manifest path to `--data-root`; to train on several datasets, list their places in one manifest as in `combined/`.

Validation files use the SALAD `<NAME>_dbImages.npy` / `<NAME>_qImages.npy` / `<NAME>_gt.npy` format and can share
one flat `val_sets/` directory, supplied with `--val-set NAME:IMAGE_ROOT:GROUND_TRUTH_DIR` (for example
`pitts30k_test:/path/to/retrieval/pittsburgh:/path/to/datasets/pittsburgh/val_sets`). The feature cache records the loaded `PlacesIndex` in its `images.json`,
so cached training works with manifest datasets too.

## Example

A runnable synthetic example lives in [`examples/salad_places/`](../examples/salad_places/): a `places.json`
with 2 cities and 4 places, images, a matching `config.yaml` and commands for `inspect_dataset`, `train` and direct
dataloader loading.

Example writer:

```python
import json

manifest = {
    "format": "vggtmu_salad_places_v1",
    "image_root": "/data/retrieval",
    "places": [
        {"key": "pittsburgh:0", "city": "pittsburgh", "images": [f"pittsburgh/images/{name}" for name in images]},
    ],
}
with open("/path/to/datasets/pittsburgh/places.json", "w") as f:
    json.dump(manifest, f, indent=1)
```
