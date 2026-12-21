"""One global attention step of VGGT-μ as small fixed-shape ONNX models, dense and sparse, for the RK3588 NPU.

Splits ASAP-3R's sparse attention (vggt_mu/sparse_global_attention.py) into the parts that can run in different places,
with the weights of VGGT-μ's global block:
- dense: the layer, normalized tokens (1, N, C) to output (1, N, C), every query attending to all N keys.
- coverage: the layer with all queries attending to the special tokens and coverage keys. Constant indices, so no
  clustering and no top keys.
- qkv: the layer's q, k and v projections, each (1, N, heads * head_dim), before q_norm and k_norm: on the NPU, these
  per-head LayerNorms at the end of a graph, and slices of one joint projection, hang it until its 6 s timeout.
- scores: k-means' assignment scores, and each cluster's scores of all keys, as two matrix products.
- attend: the clusters' attention to the keys gathered for them, then the output projection. Shapes must be fixed, so
  each cluster's queries are cut into groups of n = ceil(N / G), 2 G groups in all (always enough), each with its
  cluster's K keys: (1, groups * heads * n, head_dim) queries, (1, groups * heads * K, head_dim) keys and values, and
  (1, groups * heads, K) log(beta) biases. The bias enters as one more channel, 1 in q, as
  export_static_onnx.coverage_attention. The output's rows are (query of the group, group).
- whole: all of it in one graph, from scaled q, k and v (1, heads, N, head_dim): k-means, TopK, gathers, attention.
Every model is checked in onnxruntime against PyTorch. Writes <output-dir>/<part>_n<N>...onnx, and .npz with
its inputs and outputs, for benchmark_sparse_attention_npu.py; the attend one also holds what the CPU steps need and the
output of the whole sparse layer, sparse_global_attention.SparseGlobalAttention with the filter, on the same input.
The layer input x is random, or with --sequence the global attention's input at the first loop step on real frames:
random keys score almost alike, so fp16 rounding flips many of the top keys and inflates the sparse layer's error.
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
from benchmark_global_attention import Sequence  # noqa: E402
from export_static_onnx import coverage_attention  # noqa: E402
from pytorch_model import load_model  # noqa: E402
from sparse_global_attention import (  # noqa: E402
    GlobalAttentionConfig,
    KeySplit,
    SparseGlobalAttention,
    TokenLayout,
    assign_to_nearest,
    initial_query_ids,
    split_keys,
)
from vggtmu import VGGTMu  # noqa: E402
from vggtmu.layers import Attention  # noqa: E402

logger = get_logger(__name__)

HEADS, HEAD_DIM = 6, 64


def project(attention: Attention, out: torch.Tensor) -> torch.Tensor:
    """(1, heads, N, head_dim) attention outputs -> (1, N, C) layer outputs."""
    return attention.proj(out.transpose(1, 2).reshape(1, -1, HEADS * HEAD_DIM))


class QKV(torch.nn.Module):
    def __init__(self, attention: Attention) -> None:
        super().__init__()
        dim = HEADS * HEAD_DIM
        weights = attention.qkv.weight.detach().split(dim)
        biases = (attention.qkv.bias * attention.qkv.bias_mask).detach().split(dim)
        self.projections = torch.nn.ModuleList(torch.nn.Linear(dim, dim) for _ in range(3))
        for projection, weight, bias in zip(self.projections, weights, biases):
            projection.weight.data, projection.bias.data = weight, bias
        self.requires_grad_(False)

    def forward(self, x):
        return tuple(projection(x) for projection in self.projections)


def group_shape(num_tokens: int, num_clusters: int) -> tuple[int, int]:
    """The number of query groups and their size: a cluster of s queries takes ceil(s / size) <= s / size + 1 groups."""
    return 2 * num_clusters, -(-num_tokens // num_clusters)


class Attend(torch.nn.Module):
    """With the output projection: the attention fusion of rknn-toolkit2 2.5.0 crashes on an attention that ends the
    graph."""

    def __init__(self, attention: Attention) -> None:
        super().__init__()
        self.attention = attention

    def forward(self, q, k, v, bias):
        q, k = torch.cat([q, torch.ones_like(q[..., :1])], dim=-1), torch.cat([k, bias[..., None]], dim=-1)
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
    attention: Attention, part: str, split: KeySplit, layer_input: torch.Tensor, num_clusters: int
) -> tuple[Callable, dict, str]:
    """The model, its example inputs by name and its name's suffix."""
    num_tokens, num_keys = layer_input.shape[1], split.num_top + len(split.shared_ids)
    qkv = {name: torch.randn(1, HEADS, num_tokens, HEAD_DIM) for name in "qkv"}
    x = {"x": layer_input}
    if part == "dense":
        return attention, x, ""
    if part == "qkv":
        return QKV(attention), x, ""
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
        num_groups, group_size = group_shape(num_tokens, num_clusters)
        shapes = {
            "q": (group_size, HEAD_DIM),
            "k": (num_keys, HEAD_DIM),
            "v": (num_keys, HEAD_DIM),
            "bias": (num_keys,),
        }
        return Attend(attention), {n: torch.randn(1, num_groups * HEADS, *shape) for n, shape in shapes.items()}, suffix
    return Whole(split, num_tokens, num_clusters, iterations=2), qkv, suffix


@torch.no_grad()
def global_layer_input(model: VGGTMu, folder: Path, frames: int, width: int, height: int) -> torch.Tensor:
    """The global attention's input at the first loop step, for the sequence's first frames (every 2nd one)."""
    images = Sequence(folder, 2, width, height).images[:frames]
    inputs = []
    hook = model.global_block.attn.register_forward_pre_hook(lambda _module, args: inputs.append(args[0]))
    model(images[None])
    hook.remove()
    return inputs[0]


@torch.no_grad()
def sparse_layer_reference(
    attention: Attention, layout: TokenLayout, split: KeySplit, layer_input: torch.Tensor, config: GlobalAttentionConfig
) -> dict[str, np.ndarray]:
    """What the CPU steps of the sparse layer need, and the sparse and dense layers' outputs."""
    sparse = SparseGlobalAttention(attention, layout.num_special, config)
    sparse.grid = (layout.rows, layout.columns)
    num_tokens = layer_input.shape[1]
    sizes = [config.num_clusters, split.num_top, split.num_tail, config.kmeans_iterations]
    arrays = {
        "x": layer_input,
        "sparse": sparse(layer_input),
        "dense": attention(layer_input),
        "initial_ids": initial_query_ids(num_tokens, config.num_clusters, config.seed, torch.device("cpu")),
        "candidate_ids": split.candidate_ids,
        "shared_ids": split.shared_ids,
        "is_coverage": split.is_coverage,
        "sizes": torch.tensor(sizes + list(group_shape(num_tokens, config.num_clusters))),
        "norms": torch.stack(
            [attention.q_norm.weight, attention.q_norm.bias, attention.k_norm.weight, attention.k_norm.bias]
        ),
        "norm_epsilon": torch.tensor(attention.q_norm.eps),
        "projection_weight": attention.proj.weight.T,
        "projection_bias": attention.proj.bias,
    }
    return {f"layer/{name}": value.numpy() for name, value in arrays.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", default=["dense", "qkv", "attend"])
    parser.add_argument("--frames", type=int, default=7)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--key-budget", type=float, default=0.25)
    parser.add_argument("--num-clusters", type=int, default=16)
    parser.add_argument("--sequence", type=Path, help="A VO sequence (benchmark_global_attention.py) for real inputs")
    parser.add_argument("--output-dir", type=Path, default=Path("output/vggt_rk3588/sparse_attention"))
    args = parser.parse_args()

    model = load_model(steps=12).requires_grad_(False)
    attention = model.global_block.attn
    layout = TokenLayout(args.frames, model.num_special, args.height // 16, args.width // 16)
    num_tokens = args.frames * (layout.num_special + layout.rows * layout.columns)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.sequence:
        layer_input = global_layer_input(model, args.sequence, args.frames, args.width, args.height)
    else:
        layer_input = torch.randn(1, num_tokens, HEADS * HEAD_DIM, generator=torch.Generator().manual_seed(0))
    for part in args.parts:
        torch.manual_seed(0)
        top_key_ratio = 0.0 if part == "coverage" else 0.5
        split = split_keys(layout, args.key_budget, top_key_ratio, 0, torch.device("cpu"))
        model, inputs, suffix = build(attention, part, split, layer_input, args.num_clusters)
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
            config = GlobalAttentionConfig(
                mode="sparse", key_budget=args.key_budget, num_clusters=args.num_clusters, filter_missed_top_keys=True
            )
            arrays |= sparse_layer_reference(attention, layout, split, layer_input, config)
        np.savez(path.with_suffix(".npz"), **arrays)
        operators = sorted({node.op_type for node in simplified.graph.node})
        logger.info("%s: max difference %.1e of the range, operators %s", path.name, error, " ".join(operators))


if __name__ == "__main__":
    configure_logging()
    main()
