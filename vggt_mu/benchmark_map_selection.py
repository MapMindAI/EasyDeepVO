"""How the choice of map frames affects VGGT-μ's localization, given a rough prior of the query pose.

Each query runs through the full model (PyTorch fp32, 224x256, 12 loop steps by default) with the map frames each
strategy of map_frame_selection.py picks, map poses and all focal lengths known as in benchmark_localization.py
(`--conditioning poses+focals`). The prior only picks the frames: the model never gets it. It is the ground-truth pose
moved by exactly `--priors` METRES:DEGREES, horizontally in a random direction and in yaw with a random sign, the same
for every strategy.

`--previous-query` adds the image of the last query (of all in the session, whatever `--query-step`) that is at least
`--previous-min-delta` METRES or DEGREES from this one by ground truth, standing in for odometry. Its rows are named
<strategy>+previous_<mode>: `image` without its pose, `pose` with the pose this same configuration gave it, so every
query is localized in order and errors can carry over.

References: `edge_map_retrieval`, the frames the EdgeMap localizer's global retrieval returned (at most 8, whatever the
frame count); `edge_map`, the EdgeMap localizer's own pose (failures are misses); and `prior`, the prior itself.

A query is covered when a map frame is within COVERED_M and COVERED_DEG of its ground-truth pose; on the others no
choice of frames can do much, so the summary scores them apart.

`--salad-checkpoint` (a salad/ training checkpoint) enables salad_retrieval and salad_retrieval_near: the same
encoder pass per image gives the pose tokens, the class token and the SALAD descriptor. Map descriptors are computed
once per map.

Dataset layout (poses camera-to-world in the map frame, metres): <data-root>/maps/<map>/{images/, map.npz},
queries/<session>/images/, pairs/<session>_in_<map>.json.

Writes <output-dir>/results.csv, one row per query, prior, frame count and strategy with the picked map frames, the
pose and its errors, and summary.md. Rows already in results.csv are not run again.
"""

import argparse
import csv
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from vggtmu.conditioning import Conditioning

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))
from common.logging_utils import configure_logging, get_logger  # noqa: E402
from salad.model.encoder import SharedEncoder  # noqa: E402
from salad.model.checkpoint import load_head  # noqa: E402

try:
    from .benchmark_localization import THRESHOLDS, accuracy, pose_error
    from .map_frame_selection import PRIOR_FREE, SALAD_STRATEGIES, STRATEGIES, MapFrames, Selector, pose_distances
    from .pytorch_model import known_map_conditioning, load_model
    from .run_vggt_mu_onnx import center_crop_resize, solve_window
except ImportError:
    from benchmark_localization import THRESHOLDS, accuracy, pose_error
    from map_frame_selection import PRIOR_FREE, SALAD_STRATEGIES, STRATEGIES, MapFrames, Selector, pose_distances
    from pytorch_model import known_map_conditioning, load_model
    from run_vggt_mu_onnx import center_crop_resize, solve_window

logger = get_logger(__name__)

COVERED_M, COVERED_DEG = 2.0, 45.0
KEY = ("pair", "query_frame", "prior", "count", "strategy")
POSE_FIELDS = ("q_w", "q_x", "q_y", "q_z", "t_x", "t_y", "t_z")
FIELDS = KEY + ("covered", "map_frames", "selection_ms", "confidence", "t_m", "r_deg") + POSE_FIELDS


class Encoded(NamedTuple):
    tokens: torch.Tensor  # (P, 384) encoder tokens for the trunk
    class_descriptor: np.ndarray  # unit-length DINOv3 class token
    to_original: np.ndarray  # 3x3 map from input to original pixels
    salad_descriptor: np.ndarray | None  # None without a SALAD head
    image_size: tuple[int, int]  # original (width, height)


class Localizer:
    """The full model and optionally a SALAD head, with every image's encoder outputs kept in host memory."""

    def __init__(self, steps: int, width: int, height: int, salad_checkpoint: Path | None = None) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load_model(steps).to(self.device)
        self.encoder = SharedEncoder(self.model)
        self.salad_head = load_head(salad_checkpoint)[0].to(self.device) if salad_checkpoint else None
        self.salad_seconds, self.salad_images = 0.0, 0
        self.width, self.height = width, height
        self.encoded: dict[Path, Encoded] = {}

    @torch.no_grad()
    def encode(self, path: Path) -> Encoded:
        if path not in self.encoded:
            image_bgr = cv2.imread(str(path))
            image, to_original = center_crop_resize(image_bgr, self.width, self.height)
            features = self.encoder.features(torch.from_numpy(image)[None].to(self.device))
            tokens = self.encoder.pose_tokens(features.patch_tokens)
            class_token = features.class_token[0].float().cpu().numpy()
            descriptor = None
            if self.salad_head is not None:
                start = time.perf_counter()
                descriptor = self.salad_head(features.patch_tokens, features.class_token)[0].cpu().numpy()
                self.salad_seconds += time.perf_counter() - start
                self.salad_images += 1
            self.encoded[path] = Encoded(
                tokens[0].cpu(),
                class_token / np.linalg.norm(class_token),
                to_original,
                descriptor,
                image_bgr.shape[1::-1],
            )
        return self.encoded[path]

    def input_intrinsics(self, paths: list[Path], K: np.ndarray) -> np.ndarray:
        """The images' K, given in their original pixels, in the pixels of the model's input."""
        return np.stack([np.linalg.inv(self.encode(path).to_original) @ k for path, k in zip(paths, K)])

    @torch.no_grad()
    def localize(self, paths: list[Path], K: np.ndarray, known_c2w: np.ndarray) -> tuple[np.ndarray, float]:
        """The camera-to-world pose of the last image, the query, and its best edge confidence from the images of known
        pose, which come first."""
        encoded = [self.encode(path) for path in paths]
        input_K = self.input_intrinsics(paths, K)
        image_hw = (self.height, self.width)
        conditioning, poses_w2c, centre = known_map_conditioning(known_c2w, input_K, image_hw)
        tokens = torch.stack([item.tokens for item in encoded])[None].to(self.device)
        images = torch.empty(1, len(encoded), 3, *image_hw, device=self.device)  # only its shape is read
        outputs = self.model(images, conditioning.to(self.device), tokens=tokens)
        return solve_query(outputs, image_hw, conditioning, poses_w2c, centre, len(known_c2w))


def solve_query(
    outputs: dict[str, torch.Tensor],
    image_hw: tuple[int, int],
    conditioning: Conditioning,
    poses_w2c: torch.Tensor,
    centre: np.ndarray,
    num_known: int,
) -> tuple[np.ndarray, float]:
    """The camera-to-world pose of the last image, the query, and its best edge confidence from the num_known images of
    known pose, which come first, from the network outputs and what known_map_conditioning returned."""
    outputs = {k: v.cpu() for k, v in outputs.items()}
    c2w, _ = solve_window(outputs, image_hw, conditioning, poses_w2c)
    c2w[:, :3, 3] += centre
    return c2w[-1], float(torch.sigmoid(outputs["rel_conf"][0, :num_known, -1]).max())


def perturbed(gt_c2w: np.ndarray, metres: float, degrees: float, random: np.random.Generator) -> np.ndarray:
    """gt_c2w moved horizontally by metres and turned about the vertical (map z) by degrees."""
    heading, sign = random.uniform(0, 2 * np.pi), random.choice([-1, 1])
    prior = gt_c2w.copy()
    prior[:2, 3] += metres * np.array([np.cos(heading), np.sin(heading)])
    prior[:3, :3] = Rotation.from_euler("z", sign * degrees, degrees=True).as_matrix() @ gt_c2w[:3, :3]
    return prior


def is_covered(map_c2w: np.ndarray, gt_c2w: np.ndarray) -> bool:
    distance_m, angle_deg = pose_distances(map_c2w, gt_c2w)
    return bool(((distance_m < COVERED_M) & (angle_deg < COVERED_DEG)).any())


def result_columns(
    map_frames: list[int],
    confidence: float | None,
    c2w: np.ndarray | None,
    gt_c2w: np.ndarray,
    selection_ms: float | None = None,
) -> dict:
    row = {"map_frames": " ".join(map(str, map_frames)), "selection_ms": selection_ms, "confidence": confidence}
    row["t_m"], row["r_deg"] = pose_error(c2w, gt_c2w)
    if c2w is not None:
        quaternion = Rotation.from_matrix(c2w[:3, :3]).as_quat(scalar_first=True)
        row.update(zip(POSE_FIELDS, [*quaternion, *c2w[:3, 3]]))
    return row


def accuracy_cells(rows: list[dict]) -> list[str]:
    """Recall at each of THRESHOLDS and the median errors."""
    stats = accuracy(*(np.array([float(row[name]) for row in rows]) for name in ("t_m", "r_deg")))
    recalls = [f"{100 * stats[f'recall_{metres}m_{degrees}deg']:.1f}%" for metres, degrees in THRESHOLDS]
    return [*recalls, f"{stats['median_t_m']:.3f}", f"{stats['median_r_deg']:.2f}"]


def write_summary(
    output_dir: Path, rows: list[dict], table_of: Callable[[list[dict]], str], notes: tuple[str, ...] = ()
) -> None:
    """summary.md: the notes, a table of the covered queries' rows and one of the others'."""
    parts = [("Covered queries", 1), ("Uncovered queries", 0)]
    tables = [(title, [row for row in rows if int(row["covered"]) == value]) for title, value in parts]
    text = "\n\n".join([*notes, *(f"## {title}\n\n{table_of(subset)}" for title, subset in tables if subset)])
    (output_dir / "summary.md").write_text(text + "\n")
    logger.info("Results in %s\n%s", output_dir, text)


def summary_table(rows: list[dict]) -> str:
    """Per prior and frame count, each method's recalls over all queries and its strictest one per pair."""
    pairs = sorted({row["pair"] for row in rows})
    header = ["Prior", "Frames", "Method", "Queries", *(f"<{metres} m, {degrees}°" for metres, degrees in THRESHOLDS)]
    header += ["Median t (m)", "Median r (°)", "Selection (ms)", *pairs]
    lines = ["| " + " | ".join(header) + " |", "| --- | --- | --- |" + " ---: |" * (len(header) - 3)]
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["prior"], row["count"], row["strategy"]), []).append(row)

    for (prior, count, strategy), subset in sorted(groups.items()):
        cells = [prior or "–", count or "–", strategy, str(len(subset)), *accuracy_cells(subset)]
        selection_ms = [float(row["selection_ms"]) for row in subset if row.get("selection_ms")]
        cells.append(f"{np.median(selection_ms):.2f}" if selection_ms else "–")
        by_pair = [[row for row in subset if row["pair"] == pair] for pair in pairs]
        cells += [accuracy_cells(pair_rows)[0] if pair_rows else "–" for pair_rows in by_pair]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data/vggt_mu_map_selection"))
    parser.add_argument("--pairs", nargs="+", help="Pair names (default: all)")
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), help="Default: all available")
    parser.add_argument("--salad-checkpoint", type=Path, help="SALAD head (salad/) for the salad_* strategies")
    parser.add_argument("--counts", nargs="+", type=int, default=[5], help="Map frames per query")
    parser.add_argument("--priors", nargs="+", default=["1:15"], help="Prior errors, METRES:DEGREES")
    parser.add_argument("--previous-query", nargs="+", choices=["image", "pose"], default=[])
    parser.add_argument("--previous-min-delta", default="0.5:15", help="METRES:DEGREES, either one is enough")
    parser.add_argument("--query-step", type=int, default=5, help="Use every query-step-th query of each pair")
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--steps", type=int, default=12, help="Loop steps of the trunk")
    parser.add_argument("--output-dir", type=Path, default=Path("output/vggt_mu_map_selection"))
    args = parser.parse_args()
    min_delta_m, min_delta_deg = map(float, args.previous_min_delta.split(":"))
    if args.strategies is None:
        args.strategies = [s for s in STRATEGIES if args.salad_checkpoint or s not in SALAD_STRATEGIES]
    if not args.salad_checkpoint and set(args.strategies) & set(SALAD_STRATEGIES):
        parser.error("the salad_* strategies need --salad-checkpoint")

    localizer = Localizer(args.steps, args.width, args.height, args.salad_checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.csv"
    rows = []
    if results_path.exists():
        with open(results_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and tuple(reader.fieldnames) != FIELDS:
                parser.error(f"{results_path} has other columns (an older version): use a new --output-dir")
            rows = list(reader)
    done = {tuple(row[name] for name in KEY) for row in rows}
    with open(results_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not rows:
            writer.writeheader()

        for pair_path in sorted((args.data_root / "pairs").glob("*.json")):
            if args.pairs and pair_path.stem not in args.pairs:
                continue
            pair = json.loads(pair_path.read_text())
            map_frames = MapFrames.load(args.data_root / "maps" / pair["map"])
            map_paths = [map_frames.image_dir / name for name in map_frames.names]
            descriptors = np.stack([localizer.encode(path).class_descriptor for path in map_paths])
            salad_descriptors = (
                np.stack([localizer.encode(path).salad_descriptor for path in map_paths])
                if localizer.salad_head is not None
                else None
            )
            query_dir = args.data_root / "queries" / pair["session"] / "images"
            queries_c2w = np.array([query["gt_c2w"] for query in pair["queries"]])
            scored_frames = [str(query["query_frame"]) for query in pair["queries"][:: args.query_step]]
            # A chain with a row missing runs from the first query: the poses of unscored queries are not saved.
            chains = {
                ("" if strategy in PRIOR_FREE else prior, str(count), f"{strategy}+previous_pose")
                for prior in args.priors
                for count in args.counts
                for strategy in args.strategies
                if "pose" in args.previous_query
            }
            chains = {c for c in chains if any((pair_path.stem, frame, *c) not in done for frame in scored_frames)}
            estimated_c2w: dict[tuple, np.ndarray] = {}  # by chain and query index
            for index, query in enumerate(pair["queries"]):
                scored = index % args.query_step == 0
                if not scored and not chains:
                    continue
                query_path = query_dir / query["image"]
                gt_c2w, query_K = queries_c2w[index], np.array(query["K"])
                covered = str(int(is_covered(map_frames.c2w, gt_c2w)))
                delta_m, delta_deg = pose_distances(queries_c2w[:index], gt_c2w)
                apart = np.flatnonzero((delta_m >= min_delta_m) | (delta_deg >= min_delta_deg))
                previous = int(apart[-1]) if len(apart) else None

                def key_of(prior: str, count: int | str, strategy: str) -> tuple[str, ...]:
                    return pair_path.stem, str(query["query_frame"]), prior, str(count), strategy

                def pending(key: tuple) -> bool:
                    return scored and key not in done

                def record(
                    key: tuple,
                    picked: list[int],
                    confidence: float | None,
                    c2w: np.ndarray | None,
                    selection_ms: float | None = None,
                ) -> None:
                    if not pending(key):
                        return
                    columns = result_columns(picked, confidence, c2w, gt_c2w, selection_ms)
                    row = dict(zip(KEY, key)) | {"covered": covered} | columns
                    writer.writerow(row)
                    rows.append(row)
                    done.add(key)

                def localize(
                    picked: list[int], previous_index: int | None = None, previous_c2w: np.ndarray | None = None
                ) -> tuple[np.ndarray, float]:
                    paths, K = [map_paths[i] for i in picked], [*map_frames.K[picked]]
                    known_c2w = map_frames.c2w[picked]
                    if previous_index is not None:
                        paths.append(query_dir / pair["queries"][previous_index]["image"])
                        K.append(np.array(pair["queries"][previous_index]["K"]))
                    if previous_c2w is not None:
                        known_c2w = np.concatenate([known_c2w, previous_c2w[None]])
                    return localizer.localize([*paths, query_path], np.stack([*K, query_K]), known_c2w)

                def run(
                    key: tuple, picked: list[int], previous_index: int | None = None, selection_ms: float | None = None
                ) -> None:
                    if pending(key):
                        c2w, confidence = localize(picked, previous_index)
                        record(key, picked, confidence, c2w, selection_ms)

                edge_map = query["edge_map"]
                edge_map_c2w = np.array(edge_map["c2w"]) if "c2w" in edge_map else None
                record(key_of("", "", "edge_map"), edge_map["retrieved"], None, edge_map_c2w)
                key = key_of("", "", "edge_map_retrieval")
                if len(edge_map["retrieved"]) >= 2:
                    run(key, edge_map["retrieved"])
                else:
                    record(key, edge_map["retrieved"], None, None)
                query_encoded = localizer.encode(query_path)
                similarity = descriptors @ query_encoded.class_descriptor
                salad_similarity = (
                    salad_descriptors @ query_encoded.salad_descriptor if salad_descriptors is not None else None
                )
                for prior in args.priors:
                    metres, degrees = map(float, prior.split(":"))
                    prior_c2w = perturbed(gt_c2w, metres, degrees, np.random.default_rng(query["query_frame"]))
                    record(key_of(prior, "", "prior"), [], None, prior_c2w)
                    random = np.random.default_rng(query["query_frame"])
                    selector = Selector(
                        map_frames, prior_c2w, query_K, query_encoded.image_size, similarity, random, salad_similarity
                    )
                    for count in args.counts:
                        for strategy in args.strategies:
                            prior_key = "" if strategy in PRIOR_FREE else prior
                            start = time.perf_counter()
                            picked = STRATEGIES[strategy](selector, count)
                            selection_ms = 1000 * (time.perf_counter() - start)
                            run(key_of(prior_key, count, strategy), picked, None, selection_ms)
                            if "image" in args.previous_query:
                                key = key_of(prior_key, count, f"{strategy}+previous_image")
                                run(key, picked, previous, selection_ms)
                            key = key_of(prior_key, count, f"{strategy}+previous_pose")
                            chain = key[2:]
                            if chain in chains and (chain, index) not in estimated_c2w:
                                c2w, confidence = localize(picked, previous, estimated_c2w.get((chain, previous)))
                                estimated_c2w[chain, index] = c2w
                                record(key, picked, confidence, c2w, selection_ms)
            f.flush()
            logger.info("%s done", pair_path.stem)
    covered = np.mean([int(row["covered"]) for row in rows if row["strategy"] == "prior"]) if rows else float("nan")
    notes = [f"Query coverage (a map frame within {COVERED_M} m, {COVERED_DEG}°): {100 * covered:.1f}%"]
    if localizer.salad_images:
        notes.append(
            f"SALAD head: {1000 * localizer.salad_seconds / localizer.salad_images:.2f} ms per image on "
            f"{localizer.device}, over {localizer.salad_images} images encoded in this run"
        )
    write_summary(args.output_dir, rows, summary_table, tuple(notes))


if __name__ == "__main__":
    configure_logging()
    main()
