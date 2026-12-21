"""Time export_sparse_attention.py's models on the RK3588 NPU, and the sparse global attention layer they make up.

Runs on the board with rknn-toolkit-lite2 and numpy only. Each <name>_fp16.rknn runs on its <name>.npz inputs; the error
is the largest output difference over the output's range, the norm error that of norm_error. For an attend model, the
whole sparse layer also runs on the npz's layer input, twice: the qkv model next to it on the NPU, then the q and k
norms, k-means, top keys and the filter in numpy; then either the attend model on the NPU, on fixed-shape query groups,
or the attention and the output projection in numpy, cluster by cluster. Its norm error is against vggt_mu's sparse
layer in PyTorch. Pin numpy to the big cores for the CPU timing: taskset -c 4-7, OPENBLAS_NUM_THREADS=4.
"""

import argparse
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.logging_utils import configure_logging, get_logger  # noqa: E402

try:
    from .benchmark_split_npu import CORE_MASKS, load, time_ms
except ImportError:
    from benchmark_split_npu import CORE_MASKS, load, time_ms

logger = get_logger(__name__)

HEADS, HEAD_DIM = 6, 64


def relative_error(output: np.ndarray, reference: np.ndarray) -> float:
    return float(np.abs(output.reshape(reference.shape) - reference).max() / np.abs(reference).max())


def norm_error(output: np.ndarray, reference: np.ndarray) -> float:
    """Over all outputs: a key near a top-key or filter boundary can flip with rounding and move a few queries."""
    return float(np.linalg.norm(output.reshape(reference.shape) - reference) / np.linalg.norm(reference))


def benchmark_model(path: Path, cores: str, runs: int) -> None:
    arrays = np.load(path.with_name(path.name.replace("_fp16.rknn", ".npz")))
    inputs = [arrays[name] for name in arrays.files if name.startswith("input/")]
    expected = [arrays[name] for name in arrays.files if name.startswith("output/")]
    rknn = load(path, cores)
    run = model_runner(rknn, path.name)
    outputs = run(inputs)
    error = max(relative_error(output, reference) for output, reference in zip(outputs, expected))
    norm = max(norm_error(output, reference) for output, reference in zip(outputs, expected))
    milliseconds = time_ms(lambda: run(inputs), runs)
    logger.info("%-28s cores %-5s %7.1f ms  error %.1e, norm error %.1e", path.stem, cores, milliseconds, error, norm)
    if "layer/x" in arrays.files:
        qkv = load(path.with_name(f"qkv_n{len(arrays['layer/x'][0])}_fp16.rknn"), cores)
        benchmark_sparse_layer(model_runner(qkv, "qkv"), run, arrays, runs)
        qkv.release()
    rknn.release()


def model_runner(rknn, name: str) -> Callable[[list[np.ndarray]], list[np.ndarray]]:
    def run(inputs):
        outputs = rknn.inference(inputs=inputs)
        if outputs is None:
            raise RuntimeError(f"{name} did not run")
        return outputs

    return run


def nearest(points: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    return (points @ centroids.T - (centroids**2).sum(1) / 2).argmax(1)


def cluster_means(points: np.ndarray, assignment: np.ndarray, num_clusters: int) -> tuple[np.ndarray, np.ndarray]:
    """(..., G, C) means of the (..., N, C) points of each cluster, 0 if empty, and the (G,) sizes."""
    sizes = np.bincount(assignment, minlength=num_clusters)
    membership = np.zeros((num_clusters, len(assignment)), np.float32)
    membership[assignment, np.arange(len(assignment))] = 1
    return membership @ points / np.maximum(sizes, 1)[:, None].astype(np.float32), sizes


def layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, epsilon: float) -> np.ndarray:
    """Per head, over its channels: (1, N, heads * head_dim) -> the same."""
    x = x.reshape(-1, HEADS, HEAD_DIM)
    centered = x - x.mean(-1, keepdims=True)
    normalized = centered / np.sqrt((centered**2).mean(-1, keepdims=True) + epsilon)
    return (normalized * weight + bias).reshape(1, -1, HEADS * HEAD_DIM)


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.exp(scores - scores.max(-1, keepdims=True))
    return scores / scores.sum(-1, keepdims=True)


def select_keys(q: np.ndarray, k: np.ndarray, layer: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    """k-means on the (N, C) queries, then each cluster's top keys and the filtered coverage bias: the (N,) assignment,
    (G,) cluster sizes and (heads, G, K) key ids and bias."""
    num_clusters, num_top, num_tail, iterations = (int(n) for n in layer["layer/sizes"][:4])
    candidate_ids, shared_ids, is_coverage = (
        layer[f"layer/{n}"] for n in ("candidate_ids", "shared_ids", "is_coverage")
    )
    centroids = q[layer["layer/initial_ids"]]
    for _ in range(iterations):
        means, sizes = cluster_means(q, nearest(q, centroids), num_clusters)
        centroids = np.where(sizes[:, None] > 0, means, centroids)
    assignment = nearest(q, centroids)
    means, sizes = cluster_means(q, assignment, num_clusters)
    head_centroids = means.reshape(num_clusters, HEADS, HEAD_DIM).transpose(1, 0, 2)
    scores = head_centroids @ k.reshape(-1, HEADS, HEAD_DIM).transpose(1, 2, 0)  # (heads, G, N)
    candidate_scores = scores[..., candidate_ids]
    top = np.argpartition(candidate_scores, -num_top, axis=-1)[..., -num_top:]
    lowest_top = np.take_along_axis(candidate_scores, top, -1).min(-1, keepdims=True)
    is_missed = is_coverage & (scores[..., shared_ids] > lowest_top)
    is_weighted = is_coverage & ~is_missed
    beta = (num_tail - is_missed.sum(-1, keepdims=True)) / np.maximum(is_weighted.sum(-1, keepdims=True), 1)
    shared_bias = (is_weighted * np.log(np.maximum(beta, 1))).astype(np.float32)
    key_ids = np.concatenate([candidate_ids[top], np.broadcast_to(shared_ids, (*top.shape[:2], len(shared_ids)))], -1)
    return assignment, sizes, key_ids, np.concatenate([np.zeros(top.shape, np.float32), shared_bias], -1)


def npu_attention(run_attend: Callable, q, k, v, assignment, sizes, key_ids, key_bias, layer) -> np.ndarray:
    """The attend model on fixed-shape query groups: (N, C) inputs -> (N, C) projected outputs."""
    num_groups, group_size = (int(n) for n in layer["layer/sizes"][4:])
    order = np.argsort(assignment, kind="stable")
    starts = np.concatenate([[0], np.cumsum(sizes)])
    group_clusters = np.zeros(num_groups, dtype=np.int64)
    group_queries = np.zeros((num_groups, group_size), dtype=np.int64)
    num_used = 0
    for cluster in np.flatnonzero(sizes):
        members = order[starts[cluster] : starts[cluster + 1]]
        for begin in range(0, len(members), group_size):
            chunk = members[begin : begin + group_size]
            group_clusters[num_used] = cluster
            group_queries[num_used] = np.pad(chunk, (0, group_size - len(chunk)), mode="edge")
            num_used += 1
    heads = np.arange(HEADS)[None, :, None]  # rows of the (N * heads, head_dim) views below
    query_rows = group_queries[:, None] * HEADS + heads  # (groups, heads, n)
    key_rows = key_ids[:, group_clusters].transpose(1, 0, 2) * HEADS + heads  # (groups, heads, K)
    q_rows, k_rows, v_rows = (x.reshape(-1, HEAD_DIM).astype(np.float16) for x in (q, k, v))
    inputs = [np.take(q_rows, query_rows.ravel(), axis=0)[None]]
    inputs += [np.take(rows, key_rows.ravel(), axis=0)[None] for rows in (k_rows, v_rows)]
    bias = key_bias[:, group_clusters].astype(np.float16).transpose(1, 0, 2)
    inputs.append(np.ascontiguousarray(bias).reshape(1, -1, key_ids.shape[-1]))
    out = run_attend(inputs)[0].reshape(group_size, num_groups, -1)
    result = np.empty((len(q), out.shape[-1]), np.float32)
    result[group_queries[:num_used].reshape(-1)] = out.transpose(1, 0, 2)[:num_used].reshape(-1, out.shape[-1])
    return result


def cpu_attention(q, k, v, assignment, sizes, key_ids, key_bias, layer) -> np.ndarray:
    """Each cluster's queries, whatever their number, against its keys, then the output projection: (N, C) -> (N, C)."""
    qh, kh, vh = (x.reshape(-1, HEADS, HEAD_DIM).transpose(1, 0, 2) for x in (q, k, v))  # (heads, N, head_dim)
    out = np.empty_like(qh)
    heads = np.arange(HEADS)[:, None]
    for cluster in np.flatnonzero(sizes):
        members = np.flatnonzero(assignment == cluster)
        ids = key_ids[:, cluster]
        scores = qh[:, members] @ kh[heads, ids].transpose(0, 2, 1) + key_bias[:, cluster, None]
        out[:, members] = softmax(scores) @ vh[heads, ids]
    out = out.transpose(1, 0, 2).reshape(len(q), HEADS * HEAD_DIM)
    return out @ layer["layer/projection_weight"] + layer["layer/projection_bias"]


def sparse_layer(
    run_qkv: Callable, run_attend: Callable | None, layer: dict[str, np.ndarray], times: dict[str, list[float]]
) -> np.ndarray:
    """vggt_mu.sparse_global_attention.SparseGlobalAttention with the filter, at loop step 0: (1, N, C) -> (N, C).
    The attention runs on the NPU with run_attend, else in numpy."""
    clock = [time.perf_counter()]

    def lap(name):
        clock.append(time.perf_counter())
        times[name].append(1000 * (clock[-1] - clock[-2]))

    q, k, v = run_qkv([layer["layer/x"]])  # (1, N, heads * head_dim) projections
    lap("qkv (NPU)")
    q_weight, q_bias, k_weight, k_bias = layer["layer/norms"]
    q = layer_norm(q, q_weight, q_bias, layer["layer/norm_epsilon"])[0] * HEAD_DIM**-0.5
    k = layer_norm(k, k_weight, k_bias, layer["layer/norm_epsilon"])[0]
    lap("q and k norms")
    selection = select_keys(q, k, layer)
    lap("k-means, top keys, filter")
    if run_attend is None:
        result = cpu_attention(q, k, v[0], *selection, layer)
        lap("attention, projection (CPU)")
    else:
        result = npu_attention(run_attend, q, k, v[0], *selection, layer)
        lap("gather, attend (NPU), reorder")
    return result


def benchmark_sparse_layer(run_qkv: Callable, run_attend: Callable, layer: dict[str, np.ndarray], runs: int) -> None:
    for name, attend in (("NPU", run_attend), ("CPU", None)):
        times = defaultdict(list)
        output = sparse_layer(run_qkv, attend, layer, times)
        times.clear()
        for _ in range(runs):
            sparse_layer(run_qkv, attend, layer, times)
        totals = [sum(step) for step in zip(*times.values())]
        parts = "  ".join(f"{part} {np.median(values):.1f}" for part, values in times.items())
        logger.info(
            "sparse layer, attention on the %s: %.1f ms (%s)  norm error %.1e, dense vs sparse %.1e",
            name,
            np.median(totals),
            parts,
            norm_error(output, layer["layer/sparse"][0]),
            norm_error(layer["layer/dense"][0], layer["layer/sparse"][0]),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--cores", choices=sorted(CORE_MASKS), default="0_1_2")
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()
    for path in args.models:
        benchmark_model(path, args.cores, args.runs)


if __name__ == "__main__":
    configure_logging()
    main()
