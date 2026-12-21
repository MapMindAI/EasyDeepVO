"""Sparse against dense global attention in VGGT-μ: accuracy on VO windows, latency of every stage, peak memory.

PyTorch fp32. The stages change one thing at a time from the base configuration (25% key budget, 32 clusters, 2 k-means
iterations, coverage weighting, no warm start):
- budget: key budgets from 100% to 5%, at every frame count and image size.
- filter: without coverage weighting on missed top keys, at 25%, 10% and 5%.
- weighting: without any coverage weighting, at the same budgets.
- clusters, filter_clusters: 8 to 128 clusters, at 25% and 10%, and with the filter at 10% and 5%.
- kmeans, warm_start: 1 iteration, and warm-started centroids, with the filter, at 25% and 10%.
- coverage_only: no top keys, so no clustering or data-dependent indices, at 50%, 25% and 10%.
- coverage_steps: the same in the first 3 or 6 of the 12 loop steps only, the others dense.
- candidates: the filter and warm start together, at the budgets and clusters that did best apart.
- seed: another k-means start, with the filter, for the noise of the comparison.

Accuracy: every sequence, every --frame-step-th frame, in windows of N frames sharing one frame, as in
run_vggt_mu_onnx.py. Relative poses of adjacent frames inside each window (the same pairs at every N), the chained
trajectory's ATE after a similarity alignment in % of the path, the focal error, and against the dense model the
window's rotations, positions and path length (metric scale), in % of the path. VGGT-μ has no depth head.

Latency: one window of real frames, the median of --runs rounds that each time every configuration once, in random order,
so that clock drift hits all alike. total is images to poses (encoder, aggregator, heads and the solver on the CPU); aggregator is the
12 loop steps. Their parts come from separate runs that wait for the GPU around each part, which slows them down.

Dataset layout: <data-root>/<sequence>/{images/, gt_poses_tum.txt (frame_index tx ty tz qx qy qz qw, camera-to-world),
intrinsics.json ({image name: K})}. Writes <output-dir>/accuracy.csv, latency.csv and summary.md.
"""

import argparse
import contextlib
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from vggtmu import VGGTMu
from vggtmu.conditioning import Conditioning

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))
from common.geometry import fit_similarity  # noqa: E402
from common.logging_utils import configure_logging, get_logger  # noqa: E402

try:
    from . import sparse_global_attention
    from .pytorch_model import load_model
    from .run_vggt_mu_onnx import center_crop_resize, chain_window, solve_window, window_ids
    from .sparse_global_attention import GlobalAttentionConfig, install_global_attention
except ImportError:
    import sparse_global_attention
    from pytorch_model import load_model
    from run_vggt_mu_onnx import center_crop_resize, chain_window, solve_window, window_ids
    from sparse_global_attention import GlobalAttentionConfig, install_global_attention

logger = get_logger(__name__)

MIN_BASELINE_M = 0.05  # the direction of a shorter translation means little
PARTS = ("encoder", "frame_attention", "global_attention", "clustering", "top_keys", "gather", "attention")


def sparse(**values) -> GlobalAttentionConfig:
    return GlobalAttentionConfig(mode="sparse", **values)


def filtered(**values) -> GlobalAttentionConfig:
    return sparse(filter_missed_top_keys=True, **values)


STAGES = {
    "budget": {f"b{100 * b:g}": sparse(key_budget=b) for b in (1.0, 0.5, 0.25, 0.1, 0.05)},
    "filter": {f"b{100 * b:g} filter": filtered(key_budget=b) for b in (0.25, 0.1, 0.05)},
    "filter_clusters": {
        f"b{100 * b:g} filter G{g}": filtered(key_budget=b, num_clusters=g)
        for b in (0.1, 0.05)
        for g in (8, 16, 64, 128)
    },
    "clusters": {
        f"b{100 * b:g} G{g}": sparse(key_budget=b, num_clusters=g) for b in (0.25, 0.1) for g in (8, 16, 64, 128)
    },
    "kmeans": {f"b{100 * b:g} filter 1 iteration": filtered(key_budget=b, kmeans_iterations=1) for b in (0.25, 0.1)},
    "weighting": {
        f"b{100 * b:g} unweighted": sparse(key_budget=b, coverage_weighting=False) for b in (0.25, 0.1, 0.05)
    },
    "warm_start": {
        f"b{100 * b:g} filter warm start": filtered(key_budget=b, centroid_warm_start=True) for b in (0.25, 0.1)
    },
    "coverage_only": {f"b{100 * b:g} coverage only": sparse(key_budget=b, top_key_ratio=0) for b in (0.5, 0.25, 0.1)},
    "coverage_steps": {
        f"b{100 * b:g} coverage only, first {steps} steps": sparse(key_budget=b, top_key_ratio=0, sparse_steps=steps)
        for b, steps in ((0.5, 6), (0.25, 3), (0.25, 6))
    },
    "candidates": {
        f"b{100 * b:g} filter G{g} warm start": filtered(key_budget=b, num_clusters=g, centroid_warm_start=True)
        for b, g in ((0.25, 32), (0.15, 64), (0.1, 64), (0.1, 128))
    },
    "seed": {f"b{100 * b:g} filter seed 1": filtered(key_budget=b, seed=1) for b in (0.25, 0.1)},
}


class Sequence:
    """A sequence's model inputs and ground truth."""

    def __init__(self, folder: Path, frame_step: int, width: int, height: int) -> None:
        self.name = folder.name
        ground_truth = np.loadtxt(folder / "gt_poses_tum.txt")[::frame_step]
        self.c2w = np.tile(np.eye(4), (len(ground_truth), 1, 1))
        self.c2w[:, :3, :3] = Rotation.from_quat(ground_truth[:, 4:]).as_matrix()
        self.c2w[:, :3, 3] = ground_truth[:, 1:4]
        names = [f"{int(index):06d}.jpg" for index in ground_truth[:, 0]]
        K = json.loads((folder / "intrinsics.json").read_text())
        loaded = [center_crop_resize(cv2.imread(str(folder / "images" / name)), width, height) for name in names]
        self.images = torch.from_numpy(np.stack([image for image, _ in loaded]))
        self.focals = np.array(
            [(np.linalg.inv(to_original) @ K[name])[0, 0] for name, (_, to_original) in zip(names, loaded)]
        )


def timed_call(function, *args, **kwargs) -> tuple[object, float]:
    """The function's result and its time in ms, the GPU's work included."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = function(*args, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start)


@torch.no_grad()
def encode(model: VGGTMu, images: torch.Tensor, device: str) -> torch.Tensor:
    return torch.cat([model.encode(chunk[None].to(device))[0].cpu() for chunk in images.split(8)])


@torch.no_grad()
def predict(
    model: VGGTMu, images: torch.Tensor, device: str, tokens: torch.Tensor | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 4, 4) camera-to-world poses in metres and (N, 3, 3) intrinsics of one window."""
    tokens = None if tokens is None else tokens[None].to(device)
    outputs = {name: value.cpu() for name, value in model(images[None].to(device), tokens=tokens).items()}
    return solve_window(outputs, images.shape[-2:], Conditioning.empty(1, len(images)))


def angle_deg(rotations: np.ndarray) -> np.ndarray:
    return np.degrees(Rotation.from_matrix(rotations).magnitude())


def adjacent_errors(c2w: np.ndarray, gt_c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation-direction errors (degrees) of each frame's pose relative to the one before."""
    relative, gt_relative = (np.linalg.inv(poses[:-1]) @ poses[1:] for poses in (c2w, gt_c2w))
    rotation_errors = angle_deg(np.swapaxes(relative[:, :3, :3], 1, 2) @ gt_relative[:, :3, :3])
    t, gt_t = relative[:, :3, 3], gt_relative[:, :3, 3]
    moved = np.linalg.norm(gt_t, axis=1) > MIN_BASELINE_M
    t, gt_t = t[moved], gt_t[moved]
    cosines = (t * gt_t).sum(1) / (np.linalg.norm(t, axis=1) * np.linalg.norm(gt_t, axis=1)).clip(1e-12)
    return rotation_errors, np.degrees(np.arccos(cosines.clip(-1, 1)))


def path_length(c2w: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1).sum())


def evaluate(
    model: VGGTMu,
    sequence: Sequence,
    tokens: torch.Tensor,
    num_frames: int,
    device: str,
    dense_c2w: list[np.ndarray] | None,
) -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
    """Errors of a sequence's windows, per pair, window or sequence, and the windows' poses, from its encoder tokens."""
    errors, windows_c2w, chained = defaultdict(list), [], {}
    for index, ids in enumerate(window_ids(len(sequence.images), num_frames)):
        c2w, K = predict(model, sequence.images[ids], device, tokens[ids])
        windows_c2w.append(c2w)
        chain_window(chained, ids, c2w)
        gt_c2w = sequence.c2w[ids]
        rotation_errors, direction_errors = adjacent_errors(c2w, gt_c2w)
        errors["rotation_deg"].append(rotation_errors)
        errors["direction_deg"].append(direction_errors)
        errors["focal_percent"].append(100 * np.abs(K[:, 0, 0] / sequence.focals[ids] - 1))
        if dense_c2w is not None:
            relative, dense_relative = (np.linalg.inv(poses[0]) @ poses[1:] for poses in (c2w, dense_c2w[index]))
            difference = np.swapaxes(relative[:, :3, :3], 1, 2) @ dense_relative[:, :3, :3]
            errors["rotation_vs_dense_deg"].append(angle_deg(difference))
            distance = np.linalg.norm(relative[:, :3, 3] - dense_relative[:, :3, 3], axis=1)
            errors["position_vs_dense_percent"].append(100 * distance / path_length(dense_c2w[index]))
            errors["length_vs_dense_percent"].append([100 * abs(path_length(c2w) / path_length(dense_c2w[index]) - 1)])
    trajectory = np.stack([chained[i] for i in sorted(chained)])
    centres, gt_centres = trajectory[:, :3, 3], sequence.c2w[: len(trajectory), :3, 3]
    scale, rotation, offset = fit_similarity(centres, gt_centres)
    residuals = np.linalg.norm(scale * centres @ rotation.T + offset - gt_centres, axis=1)
    errors["ate_percent"] = [[100 * np.sqrt((residuals**2).mean()) / path_length(sequence.c2w)]]
    return {name: np.concatenate(values) for name, values in errors.items()}, windows_c2w


@contextlib.contextmanager
def timed_parts(model: VGGTMu):
    """The time spent in each of PARTS while the context is open, in ms."""
    times = dict.fromkeys(PARTS, 0.0)

    def timed(function, part):
        def run(*args, **kwargs):
            result, elapsed_ms = timed_call(function, *args, **kwargs)
            times[part] += elapsed_ms
            return result

        return run

    targets = [
        (model.encoder, "forward", "encoder"),
        (model.frame_block.attn, "forward", "frame_attention"),
        (model.global_block.attn, "forward", "global_attention"),
        (sparse_global_attention, "cluster_queries", "clustering"),
        (sparse_global_attention, "select_top_keys", "top_keys"),
        (sparse_global_attention, "gather_keys_values", "gather"),
        (sparse_global_attention, "attend", "attention"),
    ]
    with contextlib.ExitStack() as stack:
        for owner, name, part in targets:
            stack.enter_context(mock.patch.object(owner, name, timed(getattr(owner, name), part)))
        yield times


@torch.no_grad()
def measure_latency(
    model: VGGTMu, images: torch.Tensor, configs: dict[str, GlobalAttentionConfig], device: str, runs: int
) -> dict[str, dict[str, float]]:
    times = {name: defaultdict(list) for name in configs}
    tokens = model.encode(images[None].to(device))
    cond_embed = model.conditioner(Conditioning.empty(1, len(images)).to(device))
    order = np.random.default_rng(0)
    for run in range(runs + 1):  # the first is a warm-up
        for name in order.permutation(list(configs)):
            install_global_attention(model, configs[name])
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            _, total = timed_call(predict, model, images, device)
            peak_mib = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else float("nan")
            _, aggregator = timed_call(model.trunk, images[None], cond_embed, model.cfg.steps, tokens)
            with timed_parts(model) as parts:
                predict(model, images, device)
            if run:
                for key, value in {"total": total, "aggregator": aggregator, "peak_mib": peak_mib, **parts}.items():
                    times[name][key].append(value)
    return {name: {key: float(np.median(values)) for key, values in rows.items()} for name, rows in times.items()}


@torch.no_grad()
def measure_accuracy(
    model: VGGTMu,
    sequences: list[Sequence],
    tokens: list[torch.Tensor],
    configs: dict[str, GlobalAttentionConfig],
    num_frames: int,
    device: str,
) -> dict[str, dict[str, float]]:
    """Each configuration's median errors per sequence and their mean, so that every sequence weighs the same. The
    first configuration is the dense one."""
    rows, dense_c2w = {}, [None] * len(sequences)
    for name, config in configs.items():
        install_global_attention(model, config)
        results = [
            evaluate(model, *inputs, num_frames, device, c2w) for *inputs, c2w in zip(sequences, tokens, dense_c2w)
        ]
        if not rows:
            dense_c2w = [windows_c2w for _, windows_c2w in results]
        rows[name] = {}
        for metric in results[0][0]:
            medians = {
                f"{metric}/{s.name}": float(np.median(errors[metric])) for s, (errors, _) in zip(sequences, results)
            }
            rows[name] |= {metric: float(np.mean(list(medians.values())))} | medians
    return rows


def markdown_table(rows: list[dict], columns: dict[str, str]) -> str:
    """columns: field -> format spec."""
    lines = ["| " + " | ".join(columns) + " |", "| --- |" + " ---: |" * (len(columns) - 1)]
    for row in rows:
        lines.append("| " + " | ".join(format(row[c], spec) if c in row else "–" for c, spec in columns.items()) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data/vggt_mu_front_640x544"))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=["budget"])
    parser.add_argument("--frames", nargs="+", type=int, default=[2, 4, 8, 16, 32], help="Frames per window")
    parser.add_argument("--sizes", nargs="+", default=["256x256", "256x144"], help="Model inputs, WIDTHxHEIGHT")
    parser.add_argument("--frame-step", type=int, default=2, help="Use every frame-step-th frame")
    parser.add_argument("--runs", type=int, default=7, help="Timed rounds; 0 skips latency")
    parser.add_argument("--no-accuracy", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("output/vggt_mu_global_attention"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(steps=12).to(device)
    configs = {"dense": GlobalAttentionConfig()}
    for stage in args.stages:
        configs |= STAGES[stage]
    folders = sorted(path.parent for path in args.data_root.glob("*/gt_poses_tum.txt"))
    accuracy_rows, latency_rows = [], []
    for size in args.sizes:
        width, height = map(int, size.split("x"))
        window_images = Sequence(folders[-1], args.frame_step, width, height).images
        if not args.no_accuracy:
            sequences = [Sequence(folder, args.frame_step, width, height) for folder in folders]
            tokens = [encode(model, sequence.images, device) for sequence in sequences]
        for num_frames in args.frames:
            key = {"size": size, "frames": num_frames}
            if args.runs:
                rows = measure_latency(model, window_images[:num_frames], configs, device, args.runs)
                latency_rows += [key | {"config": name} | row for name, row in rows.items()]
            if not args.no_accuracy:
                rows = measure_accuracy(model, sequences, tokens, configs, num_frames, device)
                accuracy_rows += [key | {"config": name} | row for name, row in rows.items()]
            logger.info("%s, %d frames done", size, num_frames)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sections = []
    for title, rows, metrics in (
        ("Latency (ms)", latency_rows, ("total", "aggregator", *PARTS, "peak_mib")),
        (
            "Accuracy (mean of the sequences' medians)",
            accuracy_rows,
            ("rotation_deg", "direction_deg", "ate_percent", "focal_percent")
            + ("rotation_vs_dense_deg", "position_vs_dense_percent", "length_vs_dense_percent"),
        ),
    ):
        if not rows:
            continue
        fields = list(dict.fromkeys(field for row in rows for field in row))
        with open(args.output_dir / f"{title.split()[0].lower()}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        spec = ".1f" if rows is latency_rows else ".3f"
        columns = {"size": "", "frames": "", "config": ""} | dict.fromkeys(metrics, spec)
        sections.append(f"## {title}\n\n{markdown_table(rows, columns)}")
    (args.output_dir / "summary.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    logger.info("Results in %s\n%s", args.output_dir, "\n\n".join(sections))


if __name__ == "__main__":
    configure_logging()
    main()
