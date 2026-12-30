# Day-to-night MegaDepth images (local GPU, direct runtime)

Runs `black-forest-labs/flux-3-image-klein` directly in-process (no HTTP server) with a fixed dark night prompt
([day_to_night_prompt.txt](day_to_night_prompt.txt)). Each image gets its own expanded caption from the 9B prompt
upsampler (`flux-3-image-klein-pup`); prompt expansion can run one image at a time or in batches.

The preset is prompt-based, not trained weights. Generative editing can move fine features or invent details, so
inspect outputs before reusing poses and scale intrinsics `K` by `output_size / original_size`. Edit
`day_to_night_prompt.txt` to change the preset (cached captions are keyed by prompt text, so editing the prompt
re-expands captions instead of reusing stale ones).

## Environment and saved locations

Defaults live in [environment.sh](environment.sh) and can be overridden by environment variables:

| Item | Default location |
| --- | --- |
| Python virtualenv | `../envs/day_to_night` relative to repo root (`/mnt/data/yeliu/Dev/envs/day_to_night`), Python 3.12 |
| Main FLUX weights | `/mnt/data/yeliu/Dev/day_to_night_local/models/flux-3-image-klein` |
| Prompt upsampler weights | `/mnt/data/yeliu/Dev/day_to_night_local/models/flux-3-image-klein-pup` |
| Input MegaDepth root | `/mnt/data/yeliu/Dev/data/MegaDepth` (`Undistorted_SfM/<scene>/images/`) |
| Default output root | `/mnt/data/yeliu/Dev/data/MegaDepth_night_512` |

Configuration: BF16 transformer and text encoder, FP32 VAE, 16 steps, seed 0 by default. Inputs are EXIF-oriented and
resized to `--maximum-edge` (default 512) without cropping; PNG outputs and JSON sidecars record exact dimensions.
`torch==2.9.1` and `torchvision==0.24.1` are installed by `setup.sh` (torchvision is required by the Qwen3.5 video
processor). `aria2c` is needed on `PATH` for weight downloads.

## Setup on a machine

Prerequisites: `python3.12` with `venv`, `aria2c` (`apt-get install -y aria2`). For the first download of the gated
main checkpoint, accept its Hugging Face license and run `hf auth login` (or export `HF_TOKEN`). Then:

```bash
bash tools/day_to_night/setup.sh
```

`setup.sh` creates the venv if missing, installs pinned packages from `requirements.txt`, checks CUDA BF16, and
downloads any checkpoint whose `.verified_revision` marker does not match (already-verified weights are skipped).
All inference afterwards is offline (`HF_HUB_OFFLINE=1`).

## Run and continue MegaDepth

```bash
# Batch mode (default): batched prompt expansion in groups of --batch-size, per-image captions kept.
bash tools/day_to_night/run_day_to_night.sh

# Non-batch mode: one prompt expansion per image (uses the same prompt and diffusion path).
bash tools/day_to_night/run_day_to_night.sh --batch-size 1

# Explicit flags / output location:
bash tools/day_to_night/run_day_to_night.sh --batch-size 8 --maximum-edge 512 --output /path/to/night

# Direct invocation with the saved interpreter (equivalent):
/mnt/data/yeliu/Dev/envs/day_to_night/bin/python tools/day_to_night/process_megadepth.py --batch-size 8
```

Useful flags: `--scene 0011` (repeatable) restricts scenes, `--limit N` caps selected images for smoke tests. A
non-blocking lock `<output>/.day_to_night.lock` prevents two processes from writing to the same output folder.

## Progress and resume

Re-running the same command resumes automatically. Two on-disk records survive a kill at any point:

- Finished images: `<output>/<scene>/<image>.night.png` plus `<image>.night.json`. An image is only skipped once both
  exist (files are written to a temporary name and atomically renamed). At startup existing completed images are
  counted as done and skipped.
- Expanded captions: `<output>/.captions/<scene>/<image>.json`. A batch's captions are saved **before** diffusion
  starts, so if the job is killed mid-batch, resume reuses the cached captions and never re-runs prompt expansion for
  images that already have them. Partial batches on resume simply expand the remaining uncached images.

`SIGTERM`/`SIGINT` (`kill <pid>`) finish the current image, write `status: "stopped"` to `progress.json` and exit 0.
Even `SIGKILL` is safe; only the image currently mid-diffusion is redone.

### Checking progress from the progress file

`<output>/progress.json` is rewritten atomically after every image (never partially written for readers). Read it
directly (`cat <output>/progress.json`), with the `--status` flag (pure JSON to stdout, no GPU/model load):

```bash
bash tools/day_to_night/run_day_to_night.sh --status
cat /mnt/data/yeliu/Dev/data/MegaDepth_night_512/progress.json
```

Fields: `status` (`running`, `stopped`, `completed`), `updated_at`, `mode` (`batch` or `non-batch`), `batch_size`,
`maximum_edge`, `total_images`, `completed_images`, `remaining_images`, `percent_complete`,
`completed_this_run`, `failed_images_this_run`, `current_scene`, `last_completed_image`,
`mean_seconds_per_image_this_run` (wall time including batch prompt expansion), `eta_seconds`, `eta_days`, and
`recent_errors`. Failed images are left without
complete output files so the next resume retries them.

## Tests

Tests use an injected fake editor and run without weights or CUDA:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /mnt/data/yeliu/Dev/envs/day_to_night/bin/python -m pytest -q \
  tools/day_to_night/tests common/tests
```
