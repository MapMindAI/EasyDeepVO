# Day-to-night deployment (local GPU)

Usage and reproduction: [tools/day_to_night/README.md](../tools/day_to_night/README.md). The earlier Jetson Orin
HTTP service and deployment scripts were removed in favor of direct in-process execution on a CUDA workstation.

## Target and saved paths

- NVIDIA A100 80 GB PCIe (SM 8.0), driver 570.172.08, Ubuntu 24.04 container, running as root on NFS `/mnt/data`.
- Python 3.12.4 venv at `/mnt/data/yeliu/Dev/envs/day_to_night` (`../envs/day_to_night` from the repo root).
- `torch==2.9.1+cu128`, `torchvision==0.24.1+cu128`, `diffusers==0.43.0`, `transformers==5.8.1`. Python 3.12 satisfies
  Diffusers 0.43.0 natively (no `--ignore-requires-python` override). `torchvision` must be installed separately on
  x86: `Qwen3VLVideoProcessor` imports it, whereas JetPack used to supply it implicitly.
- Pinned checkpoints stored under `/mnt/data/yeliu/Dev/day_to_night_local/models/` with `.verified_revision` markers:
  - `flux-3-image-klein` at `3b767ff9b5261d71645e2ec49d87d298d955238d` (20.32 GB, SHA-256 verified per large shard).
  - `flux-3-image-klein-pup` at `a57899549f8f6f64c6c4d88db30827d496ff76d0` (18.82 GB, SHA-256 verified).
- Gated main checkpoint download requires `hf auth login` (token cached in `/root/.cache/huggingface/token`, mode 600)
  and `HF_HUB_OFFLINE=0` for `setup.sh`; inference runs offline.

## Verification log — 2026-12-29/30

- `torch` BF16 CUDA matmul and `ModularPipeline` / `Qwen3_5ForConditionalGeneration` imports pass.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` tests in `tools/day_to_night/tests` and `common/tests` pass with injected fake
  editors (batch and non-batch modes, progress JSON schema, resume after simulated crash reusing cached captions,
  partial resume, `--status` CLI). `download_models.py` download/checksum tests pass unchanged.
- Real model runs on MegaDepth (16 unseen images from scenes `0011`, `0015`, `0019`, `0022`, `maximum_edge=512`, seed 0):
  - Non-batch per-image captions (`/v1/day-to-night` before server removal): mean 22.04 s/image, median 22.55 s/image
    under mixed external GPU load (17–22 s/image on an exclusive GPU).
  - Batched B=8 pre-expansion (own caption per image) + diffusion from caption: 12.5–13.0 s/image combined in the same
    mixed-load run; caption word overlap vs non-batch averaged 0.82 Jaccard (mean length 189.1 words in both) and
    resulting night images averaged ~60.7 dB PSNR (visually indistinguishable in side-by-side contact sheet).
  - Prompt upsampling dominates per-image cost (~15 s of a ~17.5 s non-batch image on an exclusive GPU; diffusion and
    text encoding are ~2.2 s at 512 edge).
- Loading weights from NFS is slow on the first cold read (~45 MB/s NFS ceiling with mmap page faults); after page
  cache warming, model load takes a few minutes. Stopping and restarting is avoided unless necessary.
- The preset is prompt-based; pose-label accuracy of generated night images for VGGT-μ finetuning is not yet verified.
