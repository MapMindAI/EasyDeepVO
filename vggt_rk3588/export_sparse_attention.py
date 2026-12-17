"""One global attention step of VGGT-μ as small fixed-shape ONNX models, dense and sparse, for the RK3588 NPU.

Splits ASAP-3R's sparse attention (vggt_mu/sparse_global_attention.py) into the parts that can run in different places,
with the weights of VGGT-μ's global block:
- dense: the layer, normalized tokens (1, N, C) to output (1, N, C), every query attending to all N keys.
- coverage: the layer with all queries attending to the special tokens and coverage keys. Constant indices, so no
  clustering and no top keys.
- scores: k-means' assignment scores, and each cluster's scores of all keys, as two matrix products.
- attend: the clusters' attention to the keys and values gathered for them, (1, heads * G, n, head_dim) queries and
  (1, heads * G, K, head_dim) keys, q with the attention scale folded in. All G clusters have the same n = ceil(N / G)
  queries, as shapes must be fixed.
- whole: all of it in one graph, from scaled q, k and v (1, heads, N, head_dim): k-means, TopK, gathers, attention.
Every model is checked in onnxruntime against PyTorch. Writes <output-dir>/<part>_n<N>...onnx, and .npz with
its inputs and outputs, and the CPU steps' sizes, for benchmark_sparse_attention_npu.py.
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import onnxsim
import torch
from torch.nn.functional import scaled_dot_product_attention

repo_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo_root), str(repo_root / "vggt_mu")]
from common.logging_utils import configure_logging, get_logger  # noqa: E402
from export_static_onnx import coverage_attention  # noqa: E402
from pytorch_model import load_model  # noqa: E402
from sparse_global_attention import (  # noqa: E402
    KeySplit,
    TokenLayout,
    assign_to_nearest,
    initial_query_ids,
    split_keys,
)
from vggtmu.layers import Attention  # noqa: E402

logger = get_logger(__name__)

HEADS, HEAD_DIM = 6, 64


def project(attention: Attention, out: torch.Tensor) -> torch.Tensor:
    """(1, heads, N, head_dim) attention outputs -> (1, N, C) layer outputs."""
    return attention.proj(out.transpose(1, 2).reshape(1, -1, HEADS * HEAD_DIM))


class Attend(torch.nn.Module):
    """With the output projection: the attention fusion of rknn-toolkit2 2.5.0 crashes on an attention that ends the
    graph."""

    def __init__(self, attention: Attention) -> None:
        super().__init__()
        self.attention = attention

    def forward(self, q, k, v):
        return project(self.attention, scaled_dot_product_attention(q, k, v, scale=1.0))


class Scores(torch.nn.Module):
    def forward(self, points, centroids, head_centroids, k):
        return points @ centroids.transpose(1, 2), head_centroids @ k.transpose(2, 3)


class Whole(torch.nn.Module):
    """Fixed shapes: the queries sorted by cluster and cut into G equal groups, each with its own mean query."""

    def __init__(self, split: KeySplit, num_tokens: int, num_clusters: int, iterations: int) -> None:
        super().__init__()
        self.split, self.num_clusters, self.iterations = split, num_clusters, iterations
        self.initial_ids = initial_query_ids(num_tokens, num_clusters, 0, torch.device("cpu"))
        self.group_size = -(-num_tokens // num_clusters)
        self.padding = self.group_size * num_clusters - num_tokens
        self.cluster_ids = torch.arange(num_clusters)[:, None]

    def forward(self, q, k, v):
        num_tokens, clusters = q.shape[2], self.num_clusters
        points = q.transpose(1, 2).reshape(num_tokens, -1)
        centroids = points[self.initial_ids]
        for _ in range(self.iterations):
            assignment = assign_to_nearest(points, centroids)
            membership = (assignment[None] == self.cluster_ids).float()
            sizes = membership.sum(-1, keepdim=True)
            centroids = torch.where(sizes > 0, membership @ points / sizes.clamp_min(1), centroids)
        assignment = assign_to_nearest(points, centroids)
        order = (assignment * num_tokens + torch.arange(num_tokens)).float().topk(num_tokens, largest=False).indices
        padded = torch.cat([order, order[:1].expand(self.padding)])
        grouped = q[0, :, padded].reshape(HEADS, clusters, self.group_size, HEAD_DIM)
        candidates = self.split.candidate_ids
        scores = grouped.mean(2) @ k[0, :, candidates].transpose(1, 2)
        top = candidates[scores.topk(self.split.num_top, dim=-1).indices]
        keys = torch.cat([top, self.split.shared_ids.expand(HEADS, clusters, -1)], dim=-1).reshape(HEADS, -1, 1)
        k, v = (x[0].gather(1, keys.expand(-1, -1, HEAD_DIM)).reshape(HEADS, clusters, -1, HEAD_DIM) for x in (k, v))
        bias = torch.cat([torch.zeros(self.split.num_top), self.split.coverage_bias()])
        weights = (grouped @ k.transpose(2, 3) + bias).softmax(-1)
        out = (weights @ v).reshape(HEADS, -1, HEAD_DIM)[:, :num_tokens]
        rows = order.float().topk(num_tokens, largest=False).indices
        return out[:, rows][None]


class FlatInputs(torch.nn.Module):
    """A model with its 4-D inputs (1, a, b, c) given as (1, a * b, c): rknn-toolkit-lite2 rejects these 4-D ones."""

    def __init__(self, model: Callable, shapes: list[torch.Size]) -> None:
        super().__init__()
        self.model, self.shapes = model, shapes

    def forward(self, *inputs):
        return self.model(*(value.reshape(shape) for value, shape in zip(inputs, self.shapes)))


def build(
    attention: Attention, part: str, split: KeySplit, num_tokens: int, num_clusters: int
) -> tuple[Callable, dict, str]:
    """The model, its example inputs by name and its name's suffix."""
    num_keys = split.num_top + len(split.shared_ids)
    qkv = {name: torch.randn(1, HEADS, num_tokens, HEAD_DIM) for name in "qkv"}
    x = {"x": torch.randn(1, num_tokens, HEADS * HEAD_DIM)}
    if part == "dense":
        return attention, x, ""
    if part == "coverage":
        return coverage_attention(attention, [split]), x, f"_k{num_keys}"
    if part == "scores":
        inputs = {
            "points": torch.randn(1, num_tokens, HEADS * HEAD_DIM),
            "centroids": torch.randn(1, num_clusters, HEADS * HEAD_DIM),
            "head_centroids": torch.randn(1, HEADS, num_clusters, HEAD_DIM),
            "k": qkv["k"],
        }
        return Scores(), inputs, f"_g{num_clusters}"
    suffix = f"_g{num_clusters}_k{num_keys}"
    if part == "attend":
        sizes = {"q": -(-num_tokens // num_clusters), "k": num_keys, "v": num_keys}
        return (
            Attend(attention),
            {n: torch.randn(1, HEADS * num_clusters, size, HEAD_DIM) for n, size in sizes.items()},
            suffix,
        )
    return Whole(split, num_tokens, num_clusters, iterations=2), qkv, suffix


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", default=["dense", "coverage", "scores", "attend", "whole"])
    parser.add_argument("--frames", type=int, default=7)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--key-budget", type=float, default=0.25)
    parser.add_argument("--num-clusters", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=Path("output/vggt_rk3588/sparse_attention"))
    args = parser.parse_args()

    model = load_model(steps=12).requires_grad_(False)
    attention = model.global_block.attn
    layout = TokenLayout(args.frames, model.num_special, args.height // 16, args.width // 16)
    num_tokens = args.frames * (layout.num_special + layout.rows * layout.columns)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for part in args.parts:
        torch.manual_seed(0)
        top_key_ratio = 0.0 if part == "coverage" else 0.5
        split = split_keys(layout, args.key_budget, top_key_ratio, 0, torch.device("cpu"))
        model, inputs, suffix = build(attention, part, split, num_tokens, args.num_clusters)
        model = FlatInputs(model, [value.shape for value in inputs.values()])
        inputs = {name: value.reshape(1, -1, value.shape[-1]) for name, value in inputs.items()}
        path = args.output_dir / f"{part}_n{num_tokens}{suffix}.onnx"
        with torch.no_grad():
            expected = model(*inputs.values())
            torch.onnx.export(
                model, tuple(inputs.values()), str(path), input_names=list(inputs), opset_version=17, dynamo=False
            )
        simplified, ok = onnxsim.simplify(onnx.load(str(path)))
        if not ok:
            raise RuntimeError("onnxsim check failed")
        onnx.save(simplified, str(path))
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        outputs = session.run(None, {name: value.numpy() for name, value in inputs.items()})
        expected = expected if isinstance(expected, tuple) else (expected,)
        pairs = [(out, reference.numpy()) for out, reference in zip(outputs, expected)]
        error = max(np.abs(out - reference).max() / np.abs(reference).max() for out, reference in pairs)
        if error > 1e-2:  # random inputs amplify fp32 rounding, see vggt_mu/README.md
            raise RuntimeError(f"{path.name} differs from PyTorch by {error:.1e} of the output's range")
        arrays = {f"input/{name}": value.numpy() for name, value in inputs.items()}
        arrays |= {f"output/{index}": value.numpy() for index, value in enumerate(expected)}
        if part == "attend":
            num_keys = split.num_top + len(split.shared_ids)
            arrays["cpu_steps"] = np.array([num_tokens, args.num_clusters, num_keys, split.num_top])
        np.savez(path.with_suffix(".npz"), **arrays)
        operators = sorted({node.op_type for node in simplified.graph.node})
        logger.info("%s: max difference %.1e of the range, operators %s", path.name, error, " ".join(operators))


if __name__ == "__main__":
    configure_logging()
    main()
