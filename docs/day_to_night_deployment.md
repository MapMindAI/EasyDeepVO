# Day-to-night deployment

Usage and reproduction: [tools/day_to_night/README.md](../tools/day_to_night/README.md).

## Target

Jetson AGX Orin with 64 GB unified memory, Ubuntu 22.04.5, Jetson Linux R36.5, CUDA 12.6,
Python 3.10.12 and the Jetson PyTorch 2.9.1 SM 8.7 wheel. No NVMe is installed: image weights use eMMC and prompt
upsampler weights use the SD card. A 256 GB or larger NVMe remains the preferred storage upgrade.

## Verification log — 2026-12-28

- Stopped and removed the old `dots-tts.service`; deleted old projects, datasets and SD-card models.
- Cleanup recovered about 18 GB on eMMC and 17 GB on SD before downloading the new weights. All obsolete Docker
  images, containers, volumes and build caches are removed; the deployed board has about 17 GiB free on eMMC and
  11 GiB free on SD.
- Verified a CUDA BF16 matrix multiplication with PyTorch 2.9.1 and SM 8.7. Corrected CUDA library search order;
  preferring newer user-site cuBLAS libraries caused `CUBLAS_STATUS_ALLOC_FAILED`.
- The initial accelerated Hub downloader stalled. Standard HTTPS works; parallel aria2 transfers use SHA-256
  verification and resume partial downloads.
- The checks below ran before this folder was simplified (including removal of the embedding cache); the current
  version is not yet redeployed.
- Local API, downloader and shared-helper tests: 22 passed in an isolated environment and on the board's Python 3.10
  environment.
- Diffusers 0.43.0 requires Python 3.11 in its package metadata. Its unchanged official wheel was installed with a
  targeted metadata override because Jetson's CUDA wheel index offers only Python 3.10. FLUX 3 and Qwen upsampler
  imports, split pipeline component maps and BF16 CUDA matrix multiplication pass; upstream does not declare this
  Python combination supported.
- BF16 attention, FP32 convolution and component precision selection pass with cuDNN 9.3.
- The actual text encoder produces finite BF16 embeddings of shape `(1, 160, 20480)` for the day-to-night prompt.
- Both pinned checkpoint packages passed SHA-256 verification. The actual prompt upsampler produces a caption
  from the test image and day-to-night instruction, with a 21.32 GiB GPU allocation peak.
- After reboot, the service starts automatically and GDM reports `Service=gdm-autologin`, `Name=dm`, `State=active`.
  Both models remain loaded with 36.5 GiB CUDA allocations. The board remains in its existing 30 W power mode.
- Real HTTP requests pass for raw captions, raw short instructions and the day-to-night preset. Outputs are PNGs
  at the expected 512×435 or 640×544 dimensions with the pinned model revision, prompt, caption, seed and dimensions
  embedded. Both API routes were visually checked on a dataset image; this does not establish pose-label accuracy.
- `/health` and `/docs` return HTTP 200 from the workstation over the LAN. The workstation client successfully
  uploads a dataset image and writes a PNG plus its provenance sidecar; repeated preset requests reuse the caption
  and embedding caches.

The log above used the first, brighter preset prompt. On 2026-12-29 the current dark prompt was checked on four outdoor
frames sent through `/v1/edit`: median grey level 6–9 of 255, against 12 in real night images of the same place and 41
with the first prompt. Lamp positions are invented.

The preset is prompt-based; no day-to-night weight training was performed.
