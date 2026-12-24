"""Can a query be localized from map frame features computed offline, with only a few more loop steps online?

VGGT-μ loops one frame-attention and one global-attention block, so a frame's state after any loop step is a (P, C)
array that can be stored. Offline, the whole map (`--map-frames` keyframes, poses and focal lengths known) runs through
the trunk once and the state of every frame after each of its S steps is kept. Online, `--count` map frames picked
near a rough prior (map_frame_selection.py's nearest_spaced) join the query's encoder tokens, the R + 1 frames run m
more loop steps together, then the heads and the solver. The block's gates depend on the loop time, so there are
several ways to run these m steps:
- cold: the map frames' states after step S - m, the query's encoder tokens, steps S - m to S.
- warm: the same, but the query first runs steps 0 to S - m alone.
- cached: the same, but in those steps the query also attends to the stored map states, which stay as they are; m = 0
  is all the map frames frozen.
- restart: the map frames' final states, then a whole schedule of m steps from loop time 0 to 1.
- extra: the map frames' final states, then the last step m times.
- final: the query alone runs a whole schedule of m steps, attending at each to the keys and values the map frames had
  at their last step: one step's keys and values to store instead of S.
References: fresh, all R + 1 frames from their encoder tokens with a schedule of m steps (m = S is the normal model).

Each runs with these sources of map features:
- global: the whole-map run.
- global+gauge: the same, with the whole-map run's first frame, its gauge, added to the picked ones.
- local: a run of the R picked frames alone. Not available offline, as the picks depend on the query; it separates what
  the features lose by not having seen the query from what the large run changes.
- group: a run of R map frames fixed offline, the keyframe nearest to the prior and its own nearest_spaced neighbours.
  Its reference is cold with m = S, the normal model on those frames.

Same dataset, prior and covered / uncovered queries as benchmark_map_selection.py. Writes <output-dir>/results.csv, one
row per query and method, and summary.md. online_ms is the trunk and heads for one query, with
the map features, and the keys and values `cached` attends to, on the device.
"""

import argparse
import csv
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from vggtmu.conditioning import Conditioning

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))
from common.logging_utils import configure_logging, get_logger  # noqa: E402

try:
    from .benchmark_localization import THRESHOLDS, pose_error
    from .benchmark_map_selection import Localizer, accuracy_cells, is_covered, perturbed, solve_query, write_summary
    from .map_frame_selection import MapFrames, combined_distance, keyframes, pose_distances, spaced
    from .pytorch_model import known_map_conditioning
except ImportError:
    from benchmark_localization import THRESHOLDS, pose_error
    from benchmark_map_selection import Localizer, accuracy_cells, is_covered, perturbed, solve_query, write_summary
    from map_frame_selection import MapFrames, combined_distance, keyframes, pose_distances, spaced
    from pytorch_model import known_map_conditioning

logger = get_logger(__name__)

FIELDS = ("pair", "query_frame", "covered", "source", "mode", "steps", "map_frames", "confidence", "t_m", "r_deg")
FIELDS += ("online_ms",)
SOURCES = ("global", "global+gauge", "local", "group")
MLP_CHUNK_TOKENS = 2**14


@dataclass
class MapFeatures:
    """What the offline run keeps of R map frames."""

    frames: torch.Tensor  # (S, R, P, C) states after each step's frame block
    states: torch.Tensor  # (S + 1, R, P, C) states before each step and after the last
    keys_values: list  # per step, the global block's keys and values of the R frames


class LoopedTrunk:
    """VGGT-μ's trunk one loop step at a time, on (N, P, C) states of one window."""

    def __init__(self, localizer: Localizer) -> None:
        self.model, self.device = localizer.model, localizer.device
        self.rope = self.model.rope(localizer.height // 16, localizer.width // 16)
        # Per token, so chunks change nothing; its hidden layer takes most of the memory on 500 frames.
        mlp = self.model.global_block.mlp
        whole_mlp = mlp.forward
        mlp.forward = lambda x: torch.cat([whole_mlp(chunk) for chunk in x.split(MLP_CHUNK_TOKENS, dim=1)], dim=1)

    def schedule(self, steps: int) -> list[torch.Tensor]:
        times = torch.linspace(0, 1, steps).tolist() + [1.0]
        return [torch.tensor([[times[i], times[i + 1]]], device=self.device) for i in range(steps)]

    def initial(self, tokens: torch.Tensor, cond_embed: torch.Tensor) -> torch.Tensor:
        """States before the first step, from (N, P, C) encoder tokens and (N, C) conditioning."""
        special = torch.cat([self.model.camera_token, self.model.register_token], dim=2)[0]  # first frame, others
        special = torch.cat([special[:1], special[1:].expand(len(tokens) - 1, -1, -1)])
        return torch.cat([special, tokens], dim=1) + cond_embed[:, None]

    def step(self, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The states after the frame block and after the global block."""
        frame = torch.cat([self.model.frame_block(chunk, t, self.rope) for chunk in x.split(64)])
        return frame, self.model.global_block(frame.flatten(0, 1)[None], t)[0].view_as(frame)

    def trace(self, x: torch.Tensor, steps: int, store: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        """MapFeatures' frames and states of a run of all the frames x."""
        frames = torch.empty(steps, *x.shape, device=store)
        states = torch.empty(steps + 1, *x.shape, device=store)
        states[0] = x
        for i, t in enumerate(self.schedule(steps)):
            frame, x = self.step(x, t)
            frames[i], states[i + 1] = frame, x
        return frames, states

    def features(self, frames: torch.Tensor, states: torch.Tensor) -> MapFeatures:
        frames, states = frames.to(self.device), states.to(self.device)
        keys_values = [self.model.global_block.kv(frame.flatten(0, 1)[None]) for frame in frames]
        return MapFeatures(frames, states, keys_values)

    def heads(self, frame: torch.Tensor, x: torch.Tensor) -> dict[str, torch.Tensor]:
        pose_enc, feat = self.model.camera_head(torch.cat([frame, x], dim=-1)[None], self.model.num_special)
        return {"pose_enc": pose_enc, **self.model.rel_head(feat, pose_enc)}

    def run(self, x: torch.Tensor, times: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        for t in times:
            frame, x = self.step(x, t)
        return self.heads(frame, x)

    def run_query(
        self, query: torch.Tensor, times: list[torch.Tensor], keys_values: list
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The last step's states of the query alone, attending at each step to frozen map keys and values too."""
        for t, step_keys_values in zip(times, keys_values):
            frame = self.model.frame_block(query, t, self.rope)
            query = self.model.global_block.query(frame, t, step_keys_values)
        return frame, query

    def online(self, mode: str, m: int, features: MapFeatures, query: torch.Tensor) -> dict[str, torch.Tensor]:
        """The outputs for the map frames and the query, from its initial (1, P, C) state."""
        states, times = features.states, self.schedule(len(features.frames))
        if mode == "restart":
            return self.run(torch.cat([states[-1], query]), self.schedule(m))
        if mode == "extra":
            return self.run(torch.cat([states[-1], query]), times[-1:] * m)
        joined = len(times) - m
        if mode == "final":
            query_frame, query = self.run_query(query, self.schedule(m), features.keys_values[-1:] * m)
        elif mode == "cached":
            query_frame, query = self.run_query(query, times[:joined], features.keys_values[:joined])
        elif mode == "warm":
            for t in times[:joined]:
                _, query = self.step(query, t)
        if mode == "final" or m == 0:
            return self.heads(torch.cat([features.frames[-1], query_frame]), torch.cat([states[-1], query]))
        return self.run(torch.cat([states[joined], query]), times[joined:])


@dataclass
class Window:
    """R map frames of known pose, then the query: what known_map_conditioning returned for them."""

    cond: Conditioning
    poses_w2c: torch.Tensor
    centre: np.ndarray

    def restricted(self, picked: list[int]) -> "Window":
        """The picked map frames, the first one becoming the gauge of the solved poses, and the query."""
        index = [*picked, self.cond.enc.shape[1] - 1]
        per_frame = {name: getattr(self.cond, name)[:, index] for name in ("pose_mask", "fov_mask", "enc")}
        cond = replace(self.cond, **per_frame, ref=torch.zeros_like(self.cond.ref))
        return Window(cond, self.poses_w2c[:, index], self.centre)


def summary_table(rows: list[dict]) -> str:
    header = ["Source", "Mode", "Steps m", "Queries", *(f"<{tm} m, {rd}°" for tm, rd in THRESHOLDS)]
    header += ["Median t (m)", "Median r (°)", "Online (ms)"]
    lines = ["| " + " | ".join(header) + " |", "| --- | --- |" + " ---: |" * (len(header) - 2)]
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["source"], row["mode"], row["steps"]), []).append(row)
    for (source, mode, steps), subset in sorted(groups.items()):
        online_ms = np.median([row["online_ms"] for row in subset])
        cells = [source or "–", mode, str(steps), str(len(subset)), *accuracy_cells(subset), f"{online_ms:.0f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def evaluate_map(
    trunk: LoopedTrunk,
    localizer: Localizer,
    map_name: str,
    map_pairs: list[tuple[str, dict]],
    args: argparse.Namespace,
    write_row: Callable[[dict], None],
) -> None:
    """The offline run of one map, then every method on the queries of the pairs localized in it."""
    device, image_hw = localizer.device, (args.height, args.width)
    metres, degrees = map(float, args.prior.split(":"))
    map_frames = MapFrames.load(args.data_root / "maps" / map_name)
    kept = keyframes(map_frames.c2w, args.map_frames)
    names, map_c2w = map_frames.names[kept], map_frames.c2w[kept]
    map_paths = [map_frames.image_dir / name for name in names]
    whole_map_sources = [source for source in args.sources if source.startswith("global")]

    def synchronized_time() -> float:
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def nearest_spaced(pose_c2w: np.ndarray) -> list[int]:
        return spaced(map_c2w, np.argsort(combined_distance(*pose_distances(map_c2w, pose_c2w))), args.count)

    if whole_map_sources:
        map_tokens = torch.stack([localizer.encode(path)[0] for path in map_paths])
        map_K = localizer.input_intrinsics(map_paths, map_frames.K[kept])
        start = synchronized_time()
        cond, _, _ = known_map_conditioning(map_c2w, map_K, image_hw)
        embed = trunk.model.conditioner(cond.to(device))[0]
        global_frames, global_states = trunk.trace(trunk.initial(map_tokens.to(device), embed), args.steps, "cpu")
        seconds, unit_m = synchronized_time() - start, float(cond.scale[0])
        logger.info("Map %s: %d frames in %.0f s, pose unit %.1f m", map_name, len(kept), seconds, unit_m)

    schedule_lengths = sorted({*args.join_steps, args.steps})
    online_runs = [(mode, m) for mode in ("cold", "warm", "cached", "restart", "extra") for m in args.join_steps]
    online_runs += [("cached", 0), ("cold", args.steps)]
    online_runs += [("final", m) for m in schedule_lengths]
    for pair_name, pair in map_pairs:
        query_dir = args.data_root / "queries" / pair["session"] / "images"
        for query in pair["queries"][:: args.query_step]:
            query_path, gt_c2w = query_dir / query["image"], np.array(query["gt_c2w"])
            query_tokens = localizer.encode(query_path)[0][None]
            query_K = localizer.input_intrinsics([query_path], np.array(query["K"])[None])
            prior_c2w = perturbed(gt_c2w, metres, degrees, np.random.default_rng(query["query_frame"]))
            picked = nearest_spaced(prior_c2w)
            group = nearest_spaced(map_c2w[picked[0]])
            query_columns = (pair_name, query["query_frame"], int(is_covered(map_c2w, gt_c2w)))

            def window_of(frames: list[int]) -> tuple[Window, torch.Tensor]:
                """The window of these map frames and the query, and its states before the first step."""
                paths = [map_paths[i] for i in frames]
                K = np.concatenate([localizer.input_intrinsics(paths, map_frames.K[kept][frames]), query_K])
                window = Window(*known_map_conditioning(map_c2w[frames], K, image_hw))
                map_tokens = torch.stack([localizer.encode(path)[0] for path in paths])
                tokens = torch.cat([map_tokens, query_tokens]).to(device)
                return window, trunk.initial(tokens, trunk.model.conditioner(window.cond.to(device))[0])

            def record(source: str, mode: str, m: int, window: Window, frames: list[int], forward: Callable) -> None:
                start = synchronized_time()
                outputs = forward()
                online_ms = 1000 * (synchronized_time() - start)
                c2w, confidence = solve_query(
                    outputs, image_hw, window.cond, window.poses_w2c, window.centre, len(frames)
                )
                values = (*query_columns, source, mode, m, " ".join(map(str, names[frames])), confidence)
                write_row(dict(zip(FIELDS, (*values, *pose_error(c2w, gt_c2w), online_ms))))

            picked_window, picked_initial = window_of(picked)
            group_window, group_initial = window_of(group)
            query_initial = picked_initial[-1:]  # the same in every window: only its focal length is known
            for m in schedule_lengths:
                forward = lambda: trunk.run(picked_initial, trunk.schedule(m))  # noqa: E731
                record("", "fresh", m, picked_window, picked, forward)

            sources = []
            if whole_map_sources:
                whole_map = Window(*known_map_conditioning(map_c2w, np.concatenate([map_K, query_K]), image_hw))
                for source in whole_map_sources:
                    frames = picked if source == "global" else [0, *(i for i in picked if i != 0)]
                    trace = global_frames[:, frames], global_states[:, frames]
                    sources.append((source, whole_map.restricted(frames), frames, trace))
            if "local" in args.sources:
                trace = trunk.trace(picked_initial[:-1], args.steps, device)
                sources.append(("local", picked_window, picked, trace))
            if "group" in args.sources:
                trace = trunk.trace(group_initial[:-1], args.steps, device)
                sources.append(("group", group_window, group, trace))
            for source, window, frames, trace in sources:
                features = trunk.features(*trace)
                for mode, m in online_runs:
                    if (source, mode, m) == ("local", "cold", args.steps):
                        continue  # the same run as fresh
                    forward = lambda: trunk.online(mode, m, features, query_initial)  # noqa: E731
                    record(source, mode, m, window, frames, forward)
        logger.info("%s done", pair_name)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data/vggt_mu_map_selection"))
    parser.add_argument("--pairs", nargs="+", help="Pair names (default: all)")
    parser.add_argument(
        "--sources", nargs="+", choices=SOURCES, default=SOURCES, help="Sources of map features (fresh always runs)"
    )
    parser.add_argument("--map-frames", type=int, default=500, help="Keyframes of the map in the offline run")
    parser.add_argument("--count", type=int, default=4, help="Map frames per query")
    parser.add_argument("--prior", default="1:15", help="Prior error, METRES:DEGREES")
    parser.add_argument("--join-steps", nargs="+", type=int, default=[2, 4, 8], help="Values of m")
    parser.add_argument("--query-step", type=int, default=10, help="Use every query-step-th query of each pair")
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--steps", type=int, default=12, help="Loop steps S of the trunk")
    parser.add_argument("--output-dir", type=Path, default=Path("output/vggt_mu_map_features"))
    args = parser.parse_args()

    localizer = Localizer(args.steps, args.width, args.height)
    trunk = LoopedTrunk(localizer)
    pairs: dict[str, list[tuple[str, dict]]] = {}
    for path in sorted((args.data_root / "pairs").glob("*.json")):
        if not args.pairs or path.stem in args.pairs:
            pair = json.loads(path.read_text())
            pairs.setdefault(pair["map"], []).append((path.stem, pair))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with open(args.output_dir / "results.csv", "w", newline="", encoding="utf-8", buffering=1) as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()

        def write_row(row: dict) -> None:
            writer.writerow(row)
            rows.append(row)

        for map_name, map_pairs in pairs.items():
            evaluate_map(trunk, localizer, map_name, map_pairs, args, write_row)
    write_summary(args.output_dir, rows, summary_table)


if __name__ == "__main__":
    configure_logging()
    main()
