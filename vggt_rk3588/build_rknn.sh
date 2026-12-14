#!/usr/bin/env bash
# Build the split RKNN models (one-frame encoder, N-frame rest) with the Docker image (artifacts/Dockerfile):
# export_static_onnx.py, then convert_rknn.py, into output/vggt_rk3588/. Run from anywhere; needs only Docker.
set -euo pipefail

frames=5
height=144
width=256
rest_part=rest
image=ghcr.io/mapmindai/easydeepvo:latest

usage() {
    cat <<EOF
Usage: $0 [--frames N] [--height H] [--width W] [--conditioned] [--image IMAGE]
  --frames N       Frames per window of the rest model (default $frames)
  --height H       Image height, a multiple of 16 (default $height)
  --width W        Image width, a multiple of 16 (default $width)
  --conditioned    Export the rest for known poses and focal lengths (--part conditioned-rest, localization)
  --image IMAGE    Docker image (default $image)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --frames) frames=$2; shift 2 ;;
        --height) height=$2; shift 2 ;;
        --width) width=$2; shift 2 ;;
        --conditioned) rest_part=conditioned-rest; shift ;;
        --image) image=$2; shift 2 ;;
        -h | --help) usage; exit 0 ;;
        *) usage >&2; exit 1 ;;
    esac
done

repo_root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$repo_root/output/vggt_rk3588" "$HOME/.cache/torch"
run() {
    docker run --rm -u "$(id -u):$(id -g)" -v "$repo_root:/work" -v "$HOME/.cache/torch:/cache/torch" "$image" "$@"
}

size=${height}x${width}
encoder=output/vggt_rk3588/vggtmu_encoder_n1_$size.onnx
rest=output/vggt_rk3588/vggtmu_${rest_part//-/_}_n${frames}_$size.onnx

run python vggt_rk3588/export_static_onnx.py --part encoder --frames 1 --height "$height" --width "$width" \
    --output "$encoder"
run /opt/rknn/bin/python vggt_rk3588/convert_rknn.py "$encoder" --disable-rules bypass_two_transpose swap_transpose_concat
run python vggt_rk3588/export_static_onnx.py --part "$rest_part" --frames "$frames" --height "$height" \
    --width "$width" --output "$rest"
run /opt/rknn/bin/python vggt_rk3588/convert_rknn.py "$rest"
ls -l "$repo_root/${encoder%.onnx}_fp16.rknn" "$repo_root/${rest%.onnx}_fp16.rknn"
