# Localization benchmark dataset

The query/map pairs that `vggt_mu/benchmark_map_selection.py` and `vggt_mu/benchmark_map_features.py` localize, and
that the SALAD localization results on the [wiki](https://github.com/MapMindAI/EasyDeepVO/wiki/SALAD---VGGT-mu-Place-Recognition)
are measured on. The data is local and git-ignored: `data/vggt_mu_map_selection/` (545 MB). The file layout is
in the docstring of `benchmark_map_selection.py`.

## Maps

| Map | Source session (CoreMapGlobalMaps) | Place | Images |
| --- | --- | --- | ---: |
| S3 | `2026-08-11-08-51-07_6a7ae0c14b62f20cc6ae516a_0` | indoor office | 1043 |
| S5 | `2026-08-12-03-36-53_6a7be0f74b62f20cc6ae516e_0` | indoor office | 3492 |
| C | `garden_day_20260716_080819` | garden, day | 1300 |

## Pairs

`pairs/<query session>_in_<map>.json`; the benchmarks use every 5th query by default (`--query-step`), 711 in all.

| Query session | Map | Query frames | Benchmarked (every 5th) |
| --- | --- | ---: | ---: |
| `indoor-office_20260811_133749` | S3, S5 | 562 | 113 each |
| `indoor-office_20260811_134400` | S3, S5 | 315 | 63 each |
| `indoor-office_20260811_135008` | S3, S5 | 291 | 59 each |
| `garden_cloudy_20260715_122519_no_light` | C | 1204 | 241 |

Ground truth comes from merging each query session into its map with the base map fixed; the garden night ground
truth is uncertain on some frames. Each query also carries the EdgeMap localizer's result and the map frames its
global retrieval returned.

## How it was built

```bash
PYPROTO=<ArSession pyproto> python vggt_mu/make_map_selection_dataset.py --localizer-dir <vggtmu_loc_20261209>
```

It reads the `merge_localization_eval_main` export `vggtmu_loc_20261209/`: `pairs.txt` lists the merged, base-map and
query `space_map.proto.bin` files under `/mnt/car/raw/looper/benchmark/light_fusion_odom_w20_20261105/`, and
`<pair>/run.log` the EdgeMap localizer's results. Images and poses come from a `colmap/` export next to each
session's `space_map.proto.bin`. As of 2026-12-23 those `colmap/` folders are gone from the NAS, so a rebuild needs
them exported again; the script was not rerun after it moved into the repo.

## Keep it out of training

Training data must not contain these sessions or others of the same office and garden. The SALAD manifests
(`salad_datasets/colmap/places.json`, `retrieval/combined/places.json`) hold out 14 cities since run 5:

```bash
python -m salad.dataset.filter_places --manifest <places.json> --output-dir <folder> --exclude-cities \
  'arsession/2026-08-11-08-51-07_6a7ae0c14b62f20cc6ae516a_0' \
  'arsession/2026-08-12-03-36-53_6a7be0f74b62f20cc6ae516e_0' \
  'arsession/2026-08-10-07-33-35_6a797d5fb3a1e5751724b911_0' \
  'arsession/2026-08-10-08-03-31_6a79844ab3a1e5751724b912_0' \
  'arsession/2026-08-11-09-48-52_6a7aee264b62f20cc6ae516b_0' 'arsession/garden_*' 'arsession/indoor-office_*'
```

The three `2026-08-1x` sessions besides S3 and S5 are other captures of the same office. Rerun this after rebuilding
a manifest, and add the sessions of any new pair here.
