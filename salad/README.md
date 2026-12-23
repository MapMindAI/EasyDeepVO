# salad

Visual place recognition on VGGT-μ: a [SALAD](https://arxiv.org/abs/2311.15937) aggregation head trained on the
frozen VGGT-μ DINOv3 encoder, so one encoder pass per image gives both the pose tokens and a retrieval descriptor.
Training follows the official SALAD recipe (GSV-Cities, 60 places x 4 images, multi-similarity loss and miner, AdamW
6e-5, 4 epochs) with the backbone completely frozen. Status and next steps: [docs/salad_progress.md](../docs/salad_progress.md).

## Cloud quick start (A100)

```bash
pip install -r requirement.txt -r artifacts/salad_requirements.txt
git clone https://github.com/davnords/vggt-mu && export PYTHONPATH=$PWD/vggt-mu/src
python -c "from vggtmu import VGGTMu; VGGTMu.from_pretrained()"     # caches the weights in ~/.cache/torch/hub
kaggle datasets download -d amaralibey/gsv-cities && unzip -q gsv-cities.zip -d /data/GSV-Cities
python -m salad.dataset.inspect_dataset --data-root /data/GSV-Cities --config salad/configs/medium.yaml
python -m salad.train --config salad/configs/medium.yaml --data-root /data/GSV-Cities \
    --output-dir output/salad/medium --device cuda
```

`--data-root` is either a folder holding `Images/` and `Dataframes/` (GSV-Cities) or a places manifest
(`places.json`, or a folder containing it); see [docs/salad_dataset_format.md](../docs/salad_dataset_format.md).
`inspect_dataset` rejects a folder that is neither.

Without GSV-Cities, train from images on Pittsburgh + MSLS (1.2M images; a feature cache would need about 415 GB):

```bash
python -m salad.dataset.prepare_retrieval --data-root /mnt/data/retrieval --output-dir /mnt/data/salad_datasets
python -m salad.dataset.inspect_dataset --data-root /mnt/data/salad_datasets/combined/places.json \
    --config salad/configs/medium.yaml --verify-sample 2000
VAL=/mnt/data/salad_datasets/combined/val_sets
python -m salad.train --config salad/configs/medium.yaml \
    --data-root /mnt/data/salad_datasets/combined/places.json \
    --val-set pitts30k_test:/mnt/data/retrieval/pittsburgh:$VAL --val-set msls_val:/mnt/data/retrieval/MSLS:$VAL \
    --output-dir output/salad/combined_medium --device cuda
```

COLMAP reconstructions (e.g. 3D Gaussian Splatting captures) become training places too: every folder under
`--data-root` with `sparse/0/images.bin` (or `images.txt`, or `sparse/` directly) and `images/` is one city, and
places are images sharing COLMAP 3D points, at least 2 median camera steps or 30 degrees apart so consecutive
frames do not make near-duplicate positives (no metric scale needed; see the `dataset/prepare_colmap.py` docstring). A scene
that mostly repeats the images of a larger one (the same capture processed twice) is dropped with a warning, so the
same spot is not its own false negative; `--exclude-scenes` leaves out scenes by pattern. For cube-map captures,
leave out the sky and ground faces:

```bash
python -m salad.dataset.prepare_colmap --data-root /mnt/data/<3dgs datasets> --output-dir /mnt/data/salad_datasets/colmap \
    --skip-image-folders up down --exclude-scenes '*_wrong_stereo_extrinsic'
python -m salad.dataset.inspect_dataset --data-root /mnt/data/salad_datasets/colmap/places.json \
    --config salad/configs/medium.yaml --verify-sample 2000
```

## Architecture

```
image (3, H, W) in [0, 1]
  └─ VGGT-μ DINOv3 ViT-B/16 (frozen; ImageNet normalization inside, once)
       ├─ patch tokens (P, 768), P = H/16 x W/16, storage tokens dropped
       │    ├─ encoder_proj 768 -> 384 ─ VGGT-μ trunk and pose heads (frozen, unchanged)
       │    ├─ local MLP    768 -> 512 -> cluster_dim     (dropout before ReLU)
       │    └─ score MLP    768 -> 512 -> num_clusters    (dropout before ReLU)
       └─ class token (768) ─ global MLP 768 -> 512 -> token_dim
Sinkhorn (3 log-domain iterations, learnable dustbin, fp32) on the (num_clusters + 1, P) scores
  -> assignment A (num_clusters, P) without the dustbin -> V = A @ F (num_clusters, cluster_dim)
  -> L2 per cluster; descriptor = L2([L2(token) | V flattened channel-major])
```

| Config | Clusters | Cluster dim | Token dim | Descriptor | Trainable parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| small | 16 | 64 | 64 | 1088 | 1,255,057 |
| medium (default) | 32 | 64 | 64 | 2112 | 1,263,265 |
| large | 64 | 128 | 256 | 8448 | 1,411,009 |

Frozen: all 120,843,560 VGGT-μ parameters (DINOv3 85,668,864; encoder_proj 295,296; trunk and heads 34,879,400).
The head is written from the paper; it matches the official implementation's outputs (tested against a clone) and
its descriptor layout, so SALAD's training recipe and evaluation carry over. Any H and W that are multiples of 16
with more patches than clusters work (224x224: 196 patches, 256x224: 224, 144x256: 144).

| File | What it does |
| --- | --- |
| `config.py` | `TrainConfig`, the fields of `configs/*.yaml` |
| `retrieval.py` | Descriptors of a retrieval set, exact search, Recall@k (training validation and evaluation) |
| `train.py`, `evaluate.py` | The training and evaluation CLIs (`python -m salad.train`, `python -m salad.evaluate`) |
| `export_onnx.py` | CLI: a checkpoint's head to ONNX (`python -m salad.export_onnx`) |
| `models/salad_medium_head.onnx` | Run 5 (`train_20261222_101318`, best R@1 epoch 3) head, 4.8 MiB (git-lfs) |
| `model/encoder.py` | `SharedEncoder`: the frozen VGGT-μ, the DINOv3 tokens before `encoder_proj`, and the pose tokens from them |
| `model/head.py` | `SaladHead`, `log_sinkhorn`, the three presets |
| `model/loss.py` | Multi-similarity loss and miner (pytorch-metric-learning), mined-pair statistics |
| `model/checkpoint.py` | Loading VGGT-μ (EasyDeepVO's `load_model`) and a head from a checkpoint |
| `model/onnx_descriptor.py` | `OnnxDescriptor`: an exported head in onnxruntime |
| `dataset/places.py` | Places index (places.json manifest or GSV-Cities), place split, in-city batch sampler, image loading, external validation sets |
| `dataset/feature_cache.py` | The cached-features format and the datasets reading it |
| `dataset/extract_features.py`, `dataset/inspect_dataset.py` | CLIs: write the feature cache; check a dataset without training (`python -m salad.dataset.<name>`) |
| `dataset/prepare_colmap.py` | CLI: builds a places manifest from every COLMAP scene (`sparse/` + `images/`) under `--data-root`, places by co-visibility |
| `dataset/filter_places.py` | CLI: copies a places manifest without the cities matching `--exclude-cities`, e.g. to hold out a localization benchmark's scenes |
| `dataset/prepare_retrieval.py` | CLI: builds places manifests (Pittsburgh, MSLS, combined) and SALAD-format validation sets from the retrieval datasets under `--data-root` |

## Dataset

[GSV-Cities](https://github.com/amaralibey/gsv-cities) (~530k Street View images of ~62k places, 640x480; Kaggle:
`amaralibey/gsv-cities`; check its license terms before use):

```
GSV-Cities/
├── Dataframes/<City>.csv     place_id, year, month, northdeg, city_id, lat, lon, panoid; one row per image
└── Images/<city_id>/<city_id>_<place_id:07d>_<year>_<month:02d>_<northdeg:03d>_<lat>_<lon>_<panoid>.jpg
```

Every CSV in `Dataframes/` is used unless `cities` is set. Files are matched to rows by (place, year, month,
panoid), so the extension's case and lat/lon formatting do not matter. Place labels are dense across cities (the same
place id in two cities is two places). Places with fewer than `min_images_per_place` existing files are dropped.

`inspect_dataset` reports per city the CSV rows, rows without a file, files without a row, places and kept places,
the split and the batches per epoch; `--verify-images` decodes every image (`--verify-sample N` a random subset,
`--report` writes the unreadable paths). In training an unreadable image is replaced by another image of its place,
with a warning; extraction and evaluation stop on it, so verify the images before caching features.

Each batch: 60 places, 4 distinct random images each (3 positives and 236 negatives per anchor). Places are shuffled
within each city and cities kept in order, as official SALAD (`shuffle_all=False`), so negatives mostly share a city;
the order is reshuffled every epoch. Every draw, including RandAugment, is a function of (seed, epoch, place), so a
run is reproducible whatever the worker count.

Preprocessing: `center_crop` (default) is `run_vggt_mu_onnx.center_crop_resize`, the crop the localization
benchmark uses; `stretch` resizes the whole image as official SALAD does (distorting 4:3 to 7:8 at 256x224).
Training adds RandAugment (3 ops, magnitude 9). Images travel as uint8 and become floats in [0, 1] on the GPU;
`SharedEncoder` normalizes them, so nothing else may.

### Validation

- Internal (default): `internal_val_places` (1000) GSV-Cities places held out of training, chosen by a hash of
  (seed, place), so the choice of a place does not depend on the others. Per place, the first image is the query and
  the others are the database: every query has at least 3 positives and never matches itself. The split goes to
  `split_manifest.json`; its id is stored in every checkpoint.
- External: `--val-set NAME:IMAGE_ROOT:GROUND_TRUTH_DIR` (repeatable), in the format of the `datasets/` folder of
  the [official SALAD repository](https://github.com/serizba/salad): `<NAME>_dbImages.npy`, `<NAME>_qImages.npy` and
  `<NAME>_gt.npy`, or MSLS's `_qIdx.npy` / `_pIdx.npy`, with image names relative to IMAGE_ROOT. For example
  `msls_val:/data/MSLS:/path/to/salad/datasets/msls_val` (IMAGE_ROOT holds `train_val/`) and
  `pitts30k_test:/data/Pittsburgh:/path/to/salad/datasets/Pittsburgh` (IMAGE_ROOT holds `000/`…`010/` of the database
  and `queries_real/`; symlink them if your copy is laid out as `images/db/` and `images/query/`).
- `--internal-val-places 0` trains on every place; then give an external set, or no `best_r1.pt` is written.

`best_r1.pt` follows Recall@1 of the first validation set (the internal one when enabled).

## Training

```bash
python -m salad.train --config salad/configs/medium.yaml --data-root /data/GSV-Cities \
    --output-dir output/salad/medium --device cuda \
    --val-set msls_val:/data/MSLS:/path/to/salad/datasets/msls_val       # optional
```

Configuration: the `TrainConfig` defaults in `config.py` are the official recipe at 256x224;
`configs/{small,medium,large}.yaml` set only `model` and `num_workers`. Add any field below to a YAML file to change
it (unknown keys are errors); `config.yaml` in the output directory records the values used.

| Key | Default | |
| --- | --- | --- |
| `model` | medium | small, medium or large; `head:` overrides `SaladConfig` fields (dropout, Sinkhorn iterations, …) |
| `image_height`, `image_width` | 256, 224 | multiples of 16; 224x256 (W x H) is the map selection benchmark's input |
| `resize_mode` | center_crop | or stretch |
| `places_per_batch`, `images_per_place`, `min_images_per_place` | 60, 4, 4 | |
| `internal_val_places` | 1000 | 0: train on all places |
| `epochs` | 4 | |
| `learning_rate`, `weight_decay` | 6e-5, 9.5e-9 | AdamW on the head only |
| `final_lr_factor` | 0.2 | linear decay from 1 over all optimizer steps (epochs x batches per epoch) |
| `loss_alpha`, `loss_beta`, `loss_base`, `miner_epsilon` | 1, 50, 0, 0.1 | |
| `randaugment_ops`, `randaugment_magnitude` | 3, 9 | |
| `precision` | bf16 | fp32, bf16, or fp16 with gradient scaling |
| `seed` | 42 | |
| `encoder_micro_batch` | 32 | encoder chunk; the loss always sees the whole batch |
| `num_workers`, `pin_memory`, `val_batch_size`, `log_every_steps` | 8 (16 in the YAML files), true, 64, 20 | |

CLI overrides: `--epochs`, `--encoder-micro-batch`, `--num-workers`, `--precision`, `--seed`,
`--internal-val-places`. The encoder runs under `torch.no_grad` in chunks of `encoder_micro_batch`; the features of
all 240 images are concatenated, then the head, miner and loss run over the full batch, so reducing encoder memory
never shrinks the metric-learning batch. Sinkhorn, the descriptor normalization and the loss are in fp32 whatever
`precision` is.

Logged every `log_every_steps` to `train_log.csv` and TensorBoard (`tensorboard --logdir output/salad`): learning
rate, loss, mean similarity of the mined positive and negative pairs, mined pair counts, share of anchors with mined
pairs, gradient norm, images/s, peak GPU memory, elapsed and remaining time. These, and the check that the loss is
finite, are computed only on logging steps to keep host syncs out of the other steps. Validation Recall@1/5/10 per
epoch goes to `val_log.csv` and TensorBoard.

### Checkpoints and resuming

`epoch_<n>.pt`, `last.pt` and `best_r1.pt` hold the head's state dict, the head and training configuration, the
optimizer, scheduler and gradient scaler states, epoch, global step, best Recall@1, the Python, NumPy, torch and CUDA
RNG states, the encoder id (a hash of the encoder weights) and the split id; about 15 MB for
medium. The VGGT-μ weights are not included: they load from the torch hub cache.

```bash
python -m salad.train --config salad/configs/medium.yaml --data-root /data/GSV-Cities \
    --output-dir output/salad/medium --resume output/salad/medium/last.pt
```

Resuming restarts after the last completed epoch (a run interrupted mid-epoch redoes that epoch). It refuses a
checkpoint whose configuration (apart from workers, batch sizes, logging and external sets), encoder or split differs.
Checkpoints are loaded with `weights_only=False` (they hold RNG states): load only your own.

## Feature caching (optional)

```bash
python -m salad.dataset.extract_features --config salad/configs/medium.yaml \
    --data-root /data/GSV-Cities --output-dir /data/salad_features --dry-run    # dataset and disk space only
python -m salad.dataset.extract_features --config salad/configs/medium.yaml \
    --data-root /data/GSV-Cities --output-dir /data/salad_features
python -m salad.train --config salad/configs/medium.yaml \
    --feature-cache /data/salad_features --output-dir output/salad/medium_cached
```

Stores per image the fp16 patch tokens (P x 768) and class token (768) in shards of 4096 images, with `meta.json`
(encoder id, resolution, preprocessing, cities) and `images.json` (path, place label, place key per image id); the
format is described in `dataset/feature_cache.py`. One loader streams all pending images and writes them straight into the
shards' memory maps.
Size: images x (P + 1) x 768 x 2 bytes, 183 GB for 530k images at 256x224 (224x224: 160 GB, 144x256: 118 GB); the
command checks free space first. Finished shards are skipped, so an interrupted extraction resumes. Training checks
the cache against the configuration and the encoder.

Trade-off: cached training skips the encoder (much faster per step, mostly bounded by disk reads) but gets no
RandAugment and the same pixels for an image every epoch; only which 4 images represent a place changes. It is not
the official recipe: use it for fast sweeps, and the default online mode for the final model. The internal validation
uses the cache; external sets still run the encoder.

## Retrieval evaluation

```bash
python -m salad.evaluate --checkpoint output/salad/medium/best_r1.pt \
    --data-root /data/GSV-Cities --output-dir output/salad/evaluation \
    --val-set pitts30k_test:/data/Pittsburgh:/path/to/salad/datasets/Pittsburgh
```

Methods: E0 `class_token` (the normalized DINOv3 class token, today's `retrieval`), E1 `mean_patch`, E2
`class_mean_patch`, and one `salad_<model>` per `--checkpoint` (several allowed, e.g. small, medium and large
together; E3–E5 appear only for the checkpoints given). The encoder runs once per image for all of them. Reports
Recall@1/5/10, descriptor dimension, bytes per image (fp32), encoder and head time per image, search time and peak GPU
memory in `results.csv` and `summary.md`. Search is exact inner product in 4096 x 4096 chunks (no FAISS needed).
`--data-root` evaluates the held-out places of the first checkpoint's split (with a warning if the recomputed split
differs from the checkpoint's).

`--onnx salad/models/salad_medium_head.onnx` adds `onnx_<file stem>`: an exported head in onnxruntime (fp32) on the
same PyTorch encoder tokens; it can stand in for `--checkpoint`, as the file carries the checkpoint's training
configuration. On 200 Pitts30k-test queries it gives the same Recall@1/5/10 as its checkpoint (84.0 / 93.0 / 95.5).

## ONNX export

```bash
python -m salad.export_onnx --checkpoint output/salad/train_20261222_101318/best_r1.pt
# -> salad/models/salad_medium_head.onnx
```

Exports the head only: `patch_tokens` (B, P, 768) and `class_token` (B, 768), the normalized DINOv3 tokens before
`encoder_proj`, to `descriptor` (B, D). The batch is dynamic; P is fixed by the training image size (224 at 256x224).
The checkpoint's information is in the ONNX metadata key `salad_checkpoint` (JSON). The export is checked against
PyTorch in fp32 (largest difference about 1e-7).

## Localization with SALAD map frame selection

```bash
python vggt_mu/benchmark_map_selection.py --data-root data/vggt_mu_map_selection \
    --salad-checkpoint output/salad/medium/best_r1.pt \
    --strategies retrieval retrieval_near salad_retrieval salad_retrieval_near --counts 5 \
    --output-dir output/salad/localization
```

The pairs, and the sessions to keep out of training, are in
[docs/localization_benchmark_dataset.md](../docs/localization_benchmark_dataset.md).

`salad_retrieval` ranks the whole map by SALAD similarity, `salad_retrieval_near` the frames near the prior; both
keep the spacing rule and frame counts of `retrieval` / `retrieval_near`, and the pose conditioning and solver are
unchanged. Each image runs the encoder once for its pose tokens, class token and SALAD descriptor; map descriptors are
computed once per map. Query poses and ground truth never enter the descriptors or the ranking. Without
`--salad-checkpoint` the benchmark is unchanged (identical results to before on a 3-query check); the SALAD
strategies are then left out of the default list. `results.csv` gained a `selection_ms` column, so use a new
`--output-dir` for results of an older version. `summary.md` adds the selection time, the query coverage and the
SALAD head's time per image.

## Tests

```bash
PYTHONPATH=$PWD/vggt-mu/src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q salad/tests
SALAD_REFERENCE_DIR=/path/to/salad ...    # also compare the head and Sinkhorn with a clone of serizba/salad
```

Synthetic inputs only: head dimensions, norms and finiteness for every preset and resolution, Sinkhorn marginals and
stability, batched aggregation vs an explicit sum, gradients in the head and none in VGGT-μ, the shared encoder path
equal to `VGGTMu.encode` (bit-exact; with the released weights when cached), GSV-Cities indexing, sampling, split and
unreadable images on a generated folder, the loss against pytorch-metric-learning, checkpoint round trip, exact
chunked search and recall, the map selection strategies, and every CLI's `--help`. Training itself is not tested.

## Troubleshooting

- **GPU memory**: lower `encoder_micro_batch` (the loss batch stays 240). The head over 240 x 224 tokens needs well
  under 2 GB; peak memory is logged.
- **Slow steps, idle GPU**: JPEG decoding and RandAugment of 240 images per step; raise `num_workers` (16+ on a
  cloud VM), keep the dataset on local NVMe rather than a network mount, or use the feature cache for sweeps.
- **`has no Dataframes/ and Images/`**: point `--data-root` at the folder that holds both (Kaggle archives may add a
  level).
- **Missing or unmatched files** in `inspect_dataset`: an incomplete download or a renamed city folder; places
  falling below 4 images are dropped, the rest train normally.
- **Unreadable images**: `inspect_dataset --verify-images --report bad.txt`; delete or re-download them before
  extracting features.
- **Resume refused**: the configuration, VGGT-μ weights or split changed; start a new `--output-dir`.
- **fp16 overflow**: use bf16 (default) or fp32; fp16 uses a gradient scaler, and a non-finite loss on a logging step
  stops training.
