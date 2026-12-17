"""Time export_sparse_attention.py's models on the RK3588 NPU, and the steps between them on the CPU.

Runs on the board with rknn-toolkit-lite2 and numpy only. Each <name>_fp16.rknn runs on its <name>.npz inputs; the error
is the largest output difference over the output's range. After an attend model, the CPU steps run in numpy, on random data of its shapes:
what sparse attention needs per loop step when the NPU only does the matrix products and the attention.
"""

import argparse
import sys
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


def benchmark_model(path: Path, cores: str, runs: int) -> None:
    arrays = np.load(path.with_name(path.name.replace("_fp16.rknn", ".npz")))
    inputs = [arrays[name] for name in arrays.files if name.startswith("input/")]
    expected = [arrays[name] for name in arrays.files if name.startswith("output/")]
    rknn = load(path, cores)

    def infer():
        outputs = rknn.inference(inputs=inputs)
        if outputs is None:
            raise RuntimeError(f"{path.name} did not run")
        return outputs

    outputs = infer()
    errors = [np.abs(out.reshape(ref.shape) - ref).max() / np.abs(ref).max() for out, ref in zip(outputs, expected)]
    logger.info("%-28s cores %-5s %7.1f ms  error %.1e", path.stem, cores, time_ms(infer, runs), max(errors))
    rknn.release()
    if "cpu_steps" in arrays:
        benchmark_cpu_steps(*arrays["cpu_steps"], runs)


def benchmark_cpu_steps(num_tokens: int, num_clusters: int, num_keys: int, num_top: int, runs: int) -> None:
    random = np.random.default_rng(0)
    points = random.standard_normal((num_tokens, HEADS * HEAD_DIM), dtype=np.float32)
    centroids = points[:num_clusters]
    tokens = points.reshape(num_tokens, HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float16).copy()
    scores = random.standard_normal((HEADS, num_clusters, num_tokens), dtype=np.float32)
    key_ids = random.integers(num_tokens, size=(HEADS, num_clusters, num_keys))
    assignment = random.integers(num_clusters, size=num_tokens)

    def cluster():  # one k-means iteration
        nearest = (points @ centroids.T - (centroids**2).sum(1) / 2).argmax(1)
        order = nearest.argsort(kind="stable")
        return np.add.reduceat(points[order], np.unique(nearest[order], return_index=True)[1])

    steps = {
        "k-means iteration": cluster,
        "top keys": lambda: np.argpartition(scores, -num_top, axis=-1)[..., -num_top:],
        "gather queries": lambda: tokens[:, assignment.argsort(kind="stable")],
        "gather keys and values": lambda: [np.stack([t[ids] for t, ids in zip(tokens, key_ids)]) for _ in range(2)],
    }
    for name, step in steps.items():
        logger.info("CPU n%d g%d k%d %-24s %7.1f ms", num_tokens, num_clusters, num_keys, name, time_ms(step, runs))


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
