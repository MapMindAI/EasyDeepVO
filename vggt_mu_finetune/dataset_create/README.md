# COLMAP to VGGT-μ training dataset

Registers COLMAP reconstructions in a metadata-only dataset that the original
[vggt-mu](https://github.com/davnords/vggt-mu) loader (`src/vggtmu/train/data.py`) trains on. Images are neither copied
nor linked: the metadata holds their absolute paths, so convert on a machine that sees them at the training paths.
Sources are only read.

```bash
pip install -r requirement.txt -r artifacts/vggt_mu_finetune_requirements.txt
python vggt_mu_finetune/dataset_create/convert_colmap_to_vggtmu.py \
    --input /data/dataset_a /mnt/storage/dataset_b --output /data/vggtmu_training_data
python vggt_mu_finetune/dataset_create/validate_vggtmu_dataset.py --dataset /data/vggtmu_training_data
```

Train with `--data.root /data/vggtmu_training_data` in vggt-mu's `train.py` or [head_lora](../head_lora/README.md).

## Converting

`--input` takes scenes or folders searched recursively for scenes: `images/` next to `sparse/0/` with `cameras`,
`images` and `points3D`, all `.bin` or all `.txt`. Other models (`sparse/1`, ...) are ignored.

| Flag | Effect |
| --- | --- |
| (default) | Append: convert the scenes that are not in the registry yet |
| `--retry` | Also convert the skipped and failed scenes under `--input` again |
| `--rebuild` | Also convert the converted scenes under `--input` again; if that fails, the previous metadata stays and the entry gets `failed_rebuild` |
| `--min-shared-points` (15) | Drop pairs that share fewer 3D points; applies to the scenes converted in this run |
| `--workers` | Scenes in parallel; each worker holds a whole COLMAP model, so lower it for large scenes. The metadata does not depend on it |

A scene is identified by its canonical path (symlinks resolved); its id is `<folder name>_<hash of that path>`. The
converter exits with 1 if a scene failed. A scene fails when its model is incomplete or unreadable, an image is missing
or differs in size from its camera, a pose or intrinsic is invalid, or no pair survives the loader's thresholds.

### Distorted cameras

Only `PINHOLE` and `SIMPLE_PINHOLE` are accepted. One registered image with any other camera model, even with zero
distortion, marks the whole scene `skipped_distortion`; the converter never undistorts. Undistort it yourself and
convert the result, or replace the scene in place and use `--retry`:

```bash
colmap image_undistorter --image_path scene/images --input_path scene/sparse/0 --output_path scene_undistorted
mkdir scene_undistorted/sparse/0 && mv scene_undistorted/sparse/*.bin scene_undistorted/sparse/0/
```

## Output

```
vggtmu_training_data/
├── prep_scene_info/<scene id>.npy   converted scenes only; the loader reads every .npy here
├── dataset_registry.json            one entry per scene: source, status, reason, counts, camera models, time
└── dataset_summary.json             totals, overlap histogram, connectivity, failures; validation adds its findings
```

Each `.npy` is a dict (`np.load(path, allow_pickle=True).item()`), images in COLMAP image id order:

| Key | Shape | Content |
| --- | --- | --- |
| `image_paths` | (N,) str | Absolute paths |
| `intrinsics` | (N, 3, 3) float64 | `K` in pixels, as in COLMAP |
| `poses` | (N, 4, 4) float64 | World-to-camera, in the reconstruction's scale |
| `pairs` | (M, 2) int32 | Image indices, first < second |
| `overlaps` | (M,) float32 | Shared 3D points / the smaller number of 3D points of the two images |

## Validating

Checks every array, compares each file with its registry checksum, decodes every image, and rewrites
`dataset_summary.json`; exits with 1 on errors. Missing images of converted scenes appear in the summary only after a
validation. Two conditions are warnings: fewer than 24 connected images, and cameras so far from the origin (e.g.
georeferenced) that the loader's float32 poses lose precision.

## How the original loader uses it

Checked against vggt-mu `2d751cf`:

- `root / path` with an absolute path is that path, so images load from where they are.
- It builds two graphs per scene, from pairs with overlap in (0.01, 1) and in (0.35, 1). Pairs at exactly 1.0 are
  stored and counted as `perfect_overlap_pairs`, but never used.
- A sequence that outgrows its connected component is filled with random frames of the scene. If no graph has as many
  images as the sequence, the loader recurses until it crashes: lower `--data.seq-len`.
- It always returns `metric = False`, so scenes in metres do not train the metric scale.
- It expects principal points with pixel centres at integers; COLMAP's are half a pixel more. They are stored as COLMAP
  has them, as MegaDepth's preprocessing does. Only the crop depends on them; the targets use the focal lengths.
- MegaDepth's preprocessing ([D2-Net](https://github.com/mihaidusmanu/d2-net/blob/master/megadepth_utils/preprocess_scene.py))
  divides the shared points by those of the *first* image, so its overlap is asymmetric. Ours divides by the smaller
  count, hence is never lower: the thresholds keep somewhat more pairs. How DKM's published `prep_scene_info` reduced
  that matrix to one value per pair is not documented.

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q vggt_mu_finetune/dataset_create/tests
```

Synthetic scenes; `test_training_loader.py` runs the original loader and target code, and is skipped without vggt-mu on
`PYTHONPATH`.
