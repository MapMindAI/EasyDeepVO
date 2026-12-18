"""How concentrated VGGT-μ's global attention is: the share of each query's dense softmax weight (its attention mass)
that a key set holds, after ASAP-3R's Observation 1 (https://arxiv.org/abs/2612.14391, Sec. 3 and Fig. 2).

Key sets, at a key budget b, a fraction of all N tokens:
- oracle b: each query's own top b*N keys by dense weight, the upper bound of any selection at that budget.
- special: the special tokens (camera and registers), which the sparse attention always keeps.
- same frame: the keys of the query's own frame; first frame: those of the first, the reference frame.
- grid 25%: the special tokens and one patch per 2x2 window of every frame, as AVGGT.
- coverage b: the special tokens and the coverage keys of a coverage-only sparse attention (top_key_ratio 0).
- selected b: the special tokens, coverage keys and the cluster's top keys of sparse_global_attention, at its defaults.
Mass is the dense weight on the keys, without the log(beta) of coverage weighting.

Runs dense VGGT-μ (PyTorch fp32) on --windows windows of N consecutive frames per sequence and averages over the
queries, windows and sequences, for each loop step and head; sequences shorter than N are skipped. Writes
<output-dir>/attention_mass.csv and summary.md.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from vggtmu import VGGTMu

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))
from common.logging_utils import configure_logging, get_logger  # noqa: E402

try:
    from .benchmark_global_attention import Sequence, encode, markdown_table
    from .pytorch_model import load_model
    from .sparse_global_attention import (
        GlobalAttentionConfig,
        TokenLayout,
        append_shared_keys,
        cluster_queries,
        initial_query_ids,
        select_top_keys,
        split_keys,
    )
except ImportError:
    from benchmark_global_attention import Sequence, encode, markdown_table
    from pytorch_model import load_model
    from sparse_global_attention import (
        GlobalAttentionConfig,
        TokenLayout,
        append_shared_keys,
        cluster_queries,
        initial_query_ids,
        select_top_keys,
        split_keys,
    )

logger = get_logger(__name__)

ORACLE_BUDGETS = (0.05, 0.1, 0.25, 0.5)
COVERAGE_BUDGETS = (0.25, 0.5)
SELECTED_BUDGETS = (0.05, 0.1, 0.25)
WEIGHTS_PER_CHUNK = 2**24  # (heads, queries, N) attention weights held at once


def key_sets(
    q: torch.Tensor, k: torch.Tensor, layout: TokenLayout, loop_step: int
) -> tuple[dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """The fixed key sets, as (N,) masks over the keys, and the selected ones, as each cluster's
    (heads, G, K) key ids with every query's cluster."""
    num_frames, num_special, rows, columns = layout
    tokens_per_frame = num_special + rows * columns
    token = torch.arange(num_frames * tokens_per_frame, device=q.device) % tokens_per_frame
    patch = token - num_special
    is_special = token < num_special
    on_grid = (patch >= 0) & (patch // columns % 2 == 0) & (patch % columns % 2 == 0)
    is_first_frame = torch.arange(len(token), device=q.device) < tokens_per_frame
    fixed = {"special": is_special, "first frame": is_first_frame, "grid 25%": is_special | on_grid}
    for budget in COVERAGE_BUDGETS:
        split = split_keys(layout, budget, 0.0, loop_step, q.device)
        fixed[f"coverage {100 * budget:g}%"] = torch.zeros_like(is_special).index_fill(0, split.shared_ids, True)
    config, selected = GlobalAttentionConfig(), {}
    points = q.transpose(0, 1).flatten(1)
    num_clusters = min(config.num_clusters, len(points))
    start = points[initial_query_ids(len(points), num_clusters, config.seed + loop_step, q.device)]
    assignment, _ = cluster_queries(points, start, config.kmeans_iterations)
    for budget in SELECTED_BUDGETS:
        split = split_keys(layout, budget, config.top_key_ratio, loop_step, q.device)
        top_ids, _, _ = select_top_keys(q, k, assignment, num_clusters, split)
        key_ids, _ = append_shared_keys(top_ids, split, torch.zeros(1, 1, len(split.shared_ids), device=q.device))
        selected[f"selected {100 * budget:g}%"] = (key_ids, assignment)
    return fixed, selected


def attention_mass(q: torch.Tensor, k: torch.Tensor, layout: TokenLayout, loop_step: int) -> dict[str, torch.Tensor]:
    """(heads, N, D) queries and keys -> each key set's (heads,) mass, the mean over the queries."""
    heads, num_tokens, dim = q.shape
    tokens_per_frame = num_tokens // layout.num_frames
    fixed, selected = key_sets(q, k, layout, loop_step)
    frame = torch.arange(num_tokens, device=q.device) // tokens_per_frame
    oracle_counts = {f"oracle {100 * b:g}%": max(1, round(b * num_tokens)) for b in ORACLE_BUDGETS}
    sums = defaultdict(lambda: q.new_zeros(heads))
    chunk = max(1, WEIGHTS_PER_CHUNK // (heads * num_tokens))
    for start in range(0, num_tokens, chunk):
        query_ids = torch.arange(start, min(start + chunk, num_tokens), device=q.device)
        weights = (q[:, query_ids] @ k.transpose(1, 2) / dim**0.5).softmax(-1)  # (heads, chunk, N)
        cumulative = weights.sort(-1, descending=True).values.cumsum(-1)
        for name, count in oracle_counts.items():
            sums[name] += cumulative[..., count - 1].sum(-1)
        for name, mask in fixed.items():
            sums[name] += (weights * mask).sum((1, 2))
        same_frame = frame[query_ids, None] == frame
        sums["same frame"] += (weights * same_frame).sum((1, 2))
        for name, (key_ids, assignment) in selected.items():
            sums[name] += weights.gather(-1, key_ids[:, assignment[query_ids]]).sum((1, 2))
    return {name: total / num_tokens for name, total in sums.items()}


@torch.no_grad()
def measure(model: VGGTMu, tokens: torch.Tensor, height: int, width: int, device: str) -> list[dict[str, np.ndarray]]:
    """One window's mass per loop step: key set -> (heads,)."""
    attention, steps = model.global_block.attn, []
    layout = TokenLayout(len(tokens), model.num_special, height // 16, width // 16)
    original_heads = attention.heads

    def recording_heads(x, rope=None):
        q, k, v = original_heads(x, rope)
        mass = attention_mass(q[0].float(), k[0].float(), layout, len(steps))
        steps.append({name: value.cpu().numpy() for name, value in mass.items()})
        return q, k, v

    attention.heads = recording_heads
    try:
        # with tokens given, the model takes only the images' shape
        model(torch.zeros(1, len(tokens), 3, height, width, device=device), tokens=tokens[None].to(device))
    finally:
        del attention.heads
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data/vggt_mu_front_640x544"))
    parser.add_argument("--frames", nargs="+", type=int, default=[4, 8, 16, 32], help="Frames per window")
    parser.add_argument("--size", default="256x256", help="Model input, WIDTHxHEIGHT")
    parser.add_argument("--frame-step", type=int, default=2, help="Use every frame-step-th frame")
    parser.add_argument("--windows", type=int, default=3, help="Windows per sequence, evenly spread")
    parser.add_argument("--output-dir", type=Path, default=Path("output/vggt_mu_attention_mass"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(steps=12).to(device)
    width, height = map(int, args.size.split("x"))
    folders = sorted(path.parent for path in args.data_root.glob("*/gt_poses_tum.txt"))
    tokens = [encode(model, Sequence(folder, args.frame_step, width, height).images, device) for folder in folders]
    rows = []
    for num_frames in args.frames:
        windows = []  # as many per sequence, so that every sequence weighs the same
        for folder, sequence_tokens in zip(folders, tokens):
            if len(sequence_tokens) < num_frames:
                logger.info("%s: %d frames, skipped at %d", folder.name, len(sequence_tokens), num_frames)
                continue
            starts = np.linspace(0, len(sequence_tokens) - num_frames, args.windows).round().astype(int)
            windows += [measure(model, sequence_tokens[s : s + num_frames], height, width, device) for s in starts]
        for step, masses in enumerate(windows[0]):
            for name in masses:
                values = np.mean([window[step][name] for window in windows], 0)
                rows += [
                    {"frames": num_frames, "loop_step": step, "head": head, "key_set": name, "mass": float(mass)}
                    for head, mass in enumerate(values)
                ]
        logger.info("%d frames done", num_frames)
    write_results(rows, args.output_dir)


def write_results(rows: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "attention_mass.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    key_sets_order = list(dict.fromkeys(row["key_set"] for row in rows))
    frames = sorted({row["frames"] for row in rows})

    def mean_table(group: str, values) -> str:
        table = []
        for value in values:
            selected = [
                row for row in rows if row[group] == value and (group == "frames" or row["frames"] == frames[-1])
            ]
            table.append(
                {group: value}
                | {
                    name: 100 * np.mean([row["mass"] for row in selected if row["key_set"] == name])
                    for name in key_sets_order
                }
            )
        return markdown_table(table, {group: ""} | dict.fromkeys(key_sets_order, ".1f"))

    steps = sorted({row["loop_step"] for row in rows})
    heads = sorted({row["head"] for row in rows})
    sections = [
        "## Mean over loop steps and heads (% of mass)\n\n" + mean_table("frames", frames),
        f"## Per loop step, {frames[-1]} frames, mean over heads\n\n" + mean_table("loop_step", steps),
        f"## Per head, {frames[-1]} frames, mean over loop steps\n\n" + mean_table("head", heads),
    ]
    (output_dir / "summary.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    logger.info("Results in %s\n%s", output_dir, "\n\n".join(sections))


if __name__ == "__main__":
    configure_logging()
    main()
