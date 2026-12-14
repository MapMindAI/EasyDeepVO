"""VGGTMu.query (ReferenceCache) vs the full model on the localization benchmark, in PyTorch fp32.

Each query goes through vggt_mu/benchmark_localization.py's setup with the map poses and all focal lengths known: map
frames first, the query last, map translations recentred. Then:
- full_solver: the full model on the window, fix_known_edges and the averaging solver (the benchmark's pose).
- full_fused: the full model's query->map edges, fused as vggt-mu's odometry tracks a frame (fused_query_pose).
- query: the map frames run once into a ReferenceCache, then VGGTMu.query on the query frame, fused the same way.
  The query frame gets no conditioning, as upstream.
- query_focal: the same with the query's cond_embed (its known focal) added to its tokens, as the full model gets it.
vggt-mu's solver can't take query()'s edges: its rotation averaging reads only the map->query ones.

Writes <output-dir>/query_vs_full.csv, one row per query, and summary.md, recall per window size.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from vggtmu import VGGTMu
from vggtmu.conditioning import build_conditioning
from vggtmu.geometry import encoding_to_hmat, information_matrix
from vggtmu.model import VGGTMuConfig

repo_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo_root), str(repo_root / "vggt_mu")]
from benchmark_localization import SOLVER_CONFIDENCE, THRESHOLDS, intrinsics_matrix, pose_error  # noqa: E402
from common.logging_utils import configure_logging, get_logger  # noqa: E402
from export_static_onnx import load_model, reference_cache, reference_query  # noqa: E402
from run_vggt_mu_onnx import center_crop_resize, solve_window  # noqa: E402

logger = get_logger(__name__)

METHODS = ("full_solver", "full_fused", "query", "query_focal")


def fuse(candidates_c2w: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """vggtmu.odometry._fuse (that module needs gtsam): candidate poses averaged with weights from the mean diagonal
    of their translation and marginal rotation precisions."""
    precision_t = precision[..., :3, :3]
    precision_r = (
        precision[..., 3:, 3:] - (precision[..., 3:, :3] @ np.linalg.inv(precision_t)) @ precision[..., :3, 3:]
    )
    weights = []
    for P in (precision_t, precision_r):
        w = np.nan_to_num(np.diagonal(P, axis1=-2, axis2=-1).mean(-1), nan=0.0, posinf=1e8, neginf=0.0).clip(1e-8)
        weights.append(w / w.sum())
    q = Rotation.from_matrix(candidates_c2w[:, :3, :3]).as_quat()
    q = (weights[1][:, None] * q * np.where((q * q[:1]).sum(-1, keepdims=True) < 0, -1, 1)).sum(0)
    fused = np.eye(4)
    fused[:3, :3] = Rotation.from_quat(q / max(np.linalg.norm(q), 1e-8)).as_matrix()
    fused[:3, 3] = (weights[0][:, None] * candidates_c2w[:, :3, 3]).sum(0)
    return fused


def fused_query_pose(map_c2w: np.ndarray, edges: dict[str, torch.Tensor], unit_m: float) -> np.ndarray:
    """The query's camera-to-world pose from its R query->map edges in unit_m (rel_pose_enc, rel_l_params, rel_conf),
    as vggt-mu's odometry `_track`: edges above the solver's confidence (else the best one), each giving
    map_c2w @ rel, then fuse."""
    relative = encoding_to_hmat(edges["rel_pose_enc"].double().cpu()).numpy()
    cholesky, _ = information_matrix(edges["rel_l_params"].double().cpu())
    precision = (cholesky @ cholesky.mT).numpy()
    confidence = torch.sigmoid(edges["rel_conf"].double().cpu()).numpy()
    kept = confidence >= SOLVER_CONFIDENCE
    if not kept.any():
        kept[np.argmax(confidence)] = True
    relative = relative[kept]
    relative[:, :3, 3] *= unit_m
    inverse = np.array([1.0 / unit_m] * 3 + [1.0] * 3)
    return fuse(map_c2w[kept] @ relative, inverse[None, :, None] * precision[kept] * inverse[None, None, :])


@torch.no_grad()
def query_poses(model: VGGTMu, frame_dir: Path, meta: dict, width: int, height: int, device: str) -> dict | None:
    """The four poses of one query, or None when the benchmark would not use the map poses (fewer than two distinct
    map cameras)."""
    retrieved = meta.get("retrieval_initial", [])
    if len(retrieved) < 2:
        return None
    names = [r["image"] for r in retrieved] + [meta["query_image"]]
    raw_K = [intrinsics_matrix(r["intrinsics"]) for r in retrieved] + [intrinsics_matrix(meta["query_intrinsics"])]
    crops = [center_crop_resize(cv2.imread(str(frame_dir / name)), width, height) for name in names]
    input_K = np.stack([np.linalg.inv(to_original) @ K for (_, to_original), K in zip(crops, raw_K)])
    map_c2w = np.array([r["pose"]["T_wc"] for r in retrieved])
    centre = map_c2w[:, :3, 3].mean(0)
    local_c2w = np.concatenate([map_c2w, np.eye(4)[None]])
    local_c2w[:-1, :3, 3] -= centre
    poses_w2c = torch.from_numpy(np.linalg.inv(local_c2w)).float()[None]
    is_map = torch.arange(len(names))[None] < len(retrieved)
    cond = build_conditioning(
        poses_w2c,
        torch.from_numpy(input_K).float()[None],
        (height, width),
        is_map,
        torch.ones_like(is_map),
        torch.tensor([True]),
    )
    if not cond.pose_mask.any():
        return None
    images = torch.from_numpy(np.stack([image for image, _ in crops])).to(device)
    device_cond = cond.to(device)
    R = len(retrieved)
    tokens = model.encode(images[None])
    with mock.patch.object(VGGTMu, "_autocast", staticmethod(lambda images: torch.autocast("cpu", enabled=False))):
        outputs = {k: v.cpu() for k, v in model(images[None], device_cond, tokens=tokens).items()}
    cond_embed = model.conditioner(device_cond)[0]
    unit_m = float(cond.scale[0])
    full_c2w, _ = solve_window(outputs, (height, width), cond, poses_w2c)
    full_c2w[:, :3, 3] += centre
    poses = {
        "full_solver": full_c2w[R],
        "full_fused": fused_query_pose(
            map_c2w, {k: outputs[k][0, R, :R] for k in ("rel_pose_enc", "rel_l_params", "rel_conf")}, unit_m
        ),
    }
    cache = reference_cache(model, images[:R], tokens[0, :R], cond_embed[:R])
    for name, embed in (("query", None), ("query_focal", cond_embed[R])):
        edges = reference_query(model, images[R], tokens[0, R], cache, embed)
        poses[name] = fused_query_pose(map_c2w, {k: v[0] for k, v in edges.items()}, unit_m)
    return poses


def summary_table(rows: list[dict]) -> str:
    lines = [
        "| N | Queries | Method | "
        + " | ".join(f"<{tm} m, {rd}°" for tm, rd in THRESHOLDS)
        + " | Median t (m) | Median r (°) | vs full_solver t, median / p90 (m) |",
        "| ---: | ---: | --- | " + " | ".join("---:" for _ in THRESHOLDS) + " | ---: | ---: | ---: |",
    ]
    sizes = sorted({row["N"] for row in rows})
    for size in sizes + ["5-8", "all"]:
        subset = [r for r in rows if size == "all" or (size == "5-8" and 5 <= r["N"] <= 8) or r["N"] == size]
        if not subset:
            continue
        for method in METHODS:
            t = np.array([r[f"{method}_t_m"] for r in subset])
            rotation = np.array([r[f"{method}_r_deg"] for r in subset])
            recalls = " | ".join(f"{100 * np.mean((t < tm) & (rotation < rd)):.1f}%" for tm, rd in THRESHOLDS)
            difference = "–"
            if method != "full_solver":
                d = np.array([r[f"{method}_vs_full_solver_t_m"] for r in subset])
                difference = f"{np.median(d):.3f} / {np.percentile(d, 90):.3f}"
            lines.append(
                f"| {size} | {len(subset)} | {method} | {recalls} | {np.median(t):.3f} | {np.median(rotation):.2f} | "
                f"{difference} |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="Folder of <pair>/frames/<query frame>/")
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--steps", type=int, default=VGGTMuConfig.steps, help="Loop steps of the trunk")
    parser.add_argument("--limit", type=int, help="First queries of each pair only")
    parser.add_argument("--output-dir", type=Path, default=Path("output/vggt_rk3588/localization_query"))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.steps).to(device)
    rows = []
    for pair_dir in sorted(p for p in args.data_root.iterdir() if (p / "frames").is_dir()):
        frame_dirs = sorted((pair_dir / "frames").iterdir())[: args.limit]
        for frame_dir in frame_dirs:
            meta = json.loads((frame_dir / "meta.json").read_text())
            poses = query_poses(model, frame_dir, meta, args.width, args.height, device)
            if poses is None:
                continue
            gt_c2w = np.array(meta["gt_pose"]["T_wc"])
            row = {"pair": pair_dir.name, "query_frame": meta["query_frame"], "N": len(meta["retrieval_initial"]) + 1}
            for method, pose in poses.items():
                row[f"{method}_t_m"], row[f"{method}_r_deg"] = pose_error(pose, gt_c2w)
                if method != "full_solver":
                    difference = pose_error(pose, poses["full_solver"])
                    row[f"{method}_vs_full_solver_t_m"], row[f"{method}_vs_full_solver_r_deg"] = difference
            rows.append(row)
        logger.info("%s: %d queries", pair_dir.name, len(frame_dirs))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "query_vs_full.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = summary_table(rows)
    (args.output_dir / "summary.md").write_text(table + "\n")
    logger.info("Results in %s\n%s", args.output_dir, table)


if __name__ == "__main__":
    configure_logging()
    main()
