# Day-to-night dataset images on Jetson Orin

Serve `black-forest-labs/flux-3-image-klein` through two image-editing APIs:

| Endpoint | Multipart fields | Behaviour |
| --- | --- | --- |
| `POST /v1/edit` | `image`, `prompt`, optional `seed`, `maximum_edge`, `prompt_is_caption` | Arbitrary image edit; expands the prompt using the reference image |
| `POST /v1/day-to-night` | `image`, optional `seed`, `maximum_edge` | Uses [day_to_night_prompt.txt](day_to_night_prompt.txt) and expands it for the image |
| `GET /health` | — | Model revision, GPU occupancy and inference defaults; answers once the models are loaded |
| `GET /docs` | — | Interactive API reference |

The day-to-night route is a prompt preset on the original checkpoint, not trained weights. Training a day-to-night
LoRA requires training data and the separate base checkpoint. The preset asks for a severely underexposed greyscale
night with a few glaring lamps, and for unchanged scene geometry; generative editing can still move features or alter
text, so inspect outputs before reusing pose labels. Edit `day_to_night_prompt.txt` and restart the service to change
the preset.

## Configuration

Distilled transformer and text encoder in BF16, VAE in FP32 as required by the official recipe, 16 inference steps,
batch size 1, seed 0 by default. The input is EXIF-oriented, converted to RGB and reduced to at most 768 pixels on
its longest edge without cropping or stretching. `maximum_edge` accepts 512–768; smaller images are not enlarged.
Diffusers pads to its internal grid and crops back to the resized reference dimensions. Outputs are PNGs at the
processed resolution; use the recorded dimensions to scale image intrinsics.

Only one request uses the GPU at a time; another receives HTTP 429 with `Retry-After: 5`. Accepted inputs are JPEG,
PNG and WebP, at most 16 MiB per request and 32 megapixels, with sides at least 64 pixels and aspect ratio at most 12:1.
The server binds port 8000 on all interfaces and provides unauthenticated access for a trusted LAN.

Prompt expansion runs as a separate stage using the official BF16 9B upsampler, with greedy decoding and a
512-token limit. Both models stay loaded; scratch allocations are released between expansion and diffusion.
The last eight expanded captions are cached by image pixels and instruction, so changing only the seed skips expansion.
The raw route can accept an already expanded caption with `prompt_is_caption=true`.

Weights and the Diffusers implementation are pinned in [download_models.py](download_models.py) and
[requirements.txt](requirements.txt). Large downloads use parallel HTTPS through aria2 and check the Hub's SHA-256
digest. The download input goes through stdin so signed URLs and credentials stay out of process arguments and logs.
The server checks each package's verified revision marker before loading the model.

## Reproduce on the board

The target board, `JETSON_HOST` below with user `dm`, runs Ubuntu 22.04, Jetson Linux R36.5, CUDA 12.6 and Python 3.10
on an Orin (SM 8.7) with 64 GB unified memory. Keep the installed JetPack drivers, CUDA libraries and CUDA-enabled
PyTorch. The setup reuses the user-site PyTorch installation through a system-site-packages virtual environment; a
missing runtime is installed from the recorded Jetson wheel URL. This is an application cleanup, not an OS reflash or
secure disk erasure.

Diffusers 0.43.0 declares Python 3.11 or later, but the Jetson CUDA wheel index only offers Python 3.10 builds.
Setup installs the unchanged, SHA-256-pinned Diffusers wheel with a targeted `--ignore-requires-python --no-deps`
override, then resolves its dependencies normally. This Python combination is outside Diffusers' declared support;
see the deployment log for the actual import and GPU checks rather than assuming upstream compatibility.

Use an NVMe SSD of at least 256 GB when available. This board currently has a 57 GiB eMMC root filesystem and a 30 GiB
SD filesystem; the deployment stores roughly 20.3 GB of image-model weights on eMMC and 18.8 GB of upsampler weights
on SD. For NVMe, set `FLUX_MODEL_DIRECTORY` and `FLUX_UPSAMPLER_DIRECTORY` in [environment.sh](environment.sh) before
setup.

From this repository on the workstation:

```bash
export JETSON_HOST=...  # address of the board
ssh "dm@$JETSON_HOST" 'mkdir -p /home/dm/day_to_night'
tar --exclude=__pycache__ --exclude=.pytest_cache -cf - \
  tools/day_to_night common docs/day_to_night_deployment.md \
  | ssh "dm@$JETSON_HOST" 'tar -xf - -C /home/dm/day_to_night'
ssh -t "dm@$JETSON_HOST"
```

On the board, cleanup must precede setup:

```bash
cd /home/dm/day_to_night
sudo bash tools/day_to_night/cleanup_jetson.sh --execute
sudo apt-get install --no-install-recommends -y python3-venv aria2
python3 -c 'from huggingface_hub import login; login()'
bash tools/day_to_night/setup_jetson.sh
sudo bash tools/day_to_night/install_service.sh
sudo systemctl start day-to-night.service
curl --fail http://127.0.0.1:8000/health
```

The cleanup deletes `/home/dm/Development`, `gsplat_server_jobs`, ModelScope caches, standard user media/document
folders, most user caches, old SD-card contents and all Docker containers, images and volumes. It stops and removes
`dots-tts.service`. It preserves SSH keys, shell and desktop settings, installed Python/CUDA runtimes, Hugging Face
credentials and `/home/dm/day_to_night` plus `/mnt/sdcard/day_to_night`. `--execute` is mandatory.

Log in interactively to Hugging Face instead of putting tokens in shell commands or source files. The token's
account must already have access to the gated model. Setup does not accept license terms on the user's behalf.
The token is needed for downloads; inference uses local files only.

The service starts at boot independently of desktop login. The installer enables GDM automatic login for `dm`;
that setting takes effect on the next boot. It leaves the active desktop session
running. The service uses one worker and processes prompt expansion and diffusion sequentially.
Wait for `Application startup complete` in the journal before calling the API; the initial weight load takes time.

## Use

```bash
curl --fail "http://$JETSON_HOST:8000/v1/day-to-night" \
  -F image=@day.jpg -F seed=42 -F maximum_edge=768 -o night.png

curl --fail "http://$JETSON_HOST:8000/v1/edit" \
  -F image=@day.jpg -F 'prompt=Change the scene to a clear moonlit night.' \
  -F seed=42 -o edited.png

python tools/day_to_night/client.py --url "http://$JETSON_HOST:8000" \
  --input /path/to/day-images --output /path/to/night-images
python tools/day_to_night/client.py --url "http://$JETSON_HOST:8000" \
  --input day.jpg --output /path/to/edits \
  --prompt 'Change the scene to a clear moonlit night.' --maximum-edge 512
```

If an HTTP proxy is configured, include the board's address in `NO_PROXY` for LAN requests.

The client processes a directory sequentially and stops before the first request if any output exists. `day.jpg`
becomes `day.jpg.night.png` with `day.jpg.night.json` alongside it. PNG metadata under `day_to_night` records the
model revision, instruction, expanded caption, seed, steps, precision, dimensions and inference duration; the JSON
adds the source path. The server retains neither uploaded images nor generated results. GPU results may vary slightly
across runtime versions even with the same seed.

## Operations and validation

```bash
sudo systemctl status day-to-night.service
sudo journalctl -u day-to-night.service -f
sudo systemctl restart day-to-night.service
```

If startup hits its retry limit, fix the loading error, run `sudo systemctl reset-failed day-to-night.service`, then
restart it. CUDA must resolve JetPack's `/usr/local/cuda-12.6/lib64` before newer pip CUDA libraries;
[environment.sh](environment.sh) includes the existing cuDSS path without preferring incompatible pip cuBLAS.

API tests use an injected editor and do not download or load the model:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tools/day_to_night/tests common/tests
```

See [deployment status](../../docs/day_to_night_deployment.md) for checks performed on the board. The API tests
cover validation, provenance, concurrency and error recovery; actual model inference requires the GPU smoke test.

Official references: [model card](https://huggingface.co/black-forest-labs/flux-3-image-klein),
[prompt upsampler](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup),
[Diffusers FLUX 3 source](https://github.com/huggingface/diffusers/tree/main/src/diffusers/modular_pipelines/flux3).
