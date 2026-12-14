"""Time the localization split as vggt-mu's ReferenceCache (export_static_onnx.py --part cache / query) on the RK3588
NPU: the one-frame encoder, the cache model on R map frames, the query model (cache inputs in fp32 and in fp16), and
per query with the cache reused or rebuilt. With --rest, also the conditioned rest of R + 1 frames, for comparison.

The inputs are random: the NPU's time does not depend on them. Runs on the board with rknn-toolkit-lite2 and numpy only.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.logging_utils import configure_logging, get_logger  # noqa: E402

try:
    from .benchmark_split_npu import encode, load, time_ms
except ImportError:
    from benchmark_split_npu import encode, load, time_ms

logger = get_logger(__name__)

NUM_SPECIAL = 17  # camera and register tokens per frame
DIM = 384


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("encoder", type=Path, help="One-frame encoder (--part encoder --frames 1)")
    parser.add_argument("cache", type=Path, help="Cache model (--part cache --frames R)")
    parser.add_argument("query", type=Path, help="Query model (--part query --frames R)")
    parser.add_argument("--map-frames", type=int, required=True, help="R, the models' --frames")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--rest", type=Path, help="Conditioned rest of R + 1 frames (--part conditioned-rest)")
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    R = args.map_frames
    rng = np.random.default_rng(0)
    tokens_per_frame = NUM_SPECIAL + args.height * args.width // 256
    frame = rng.random((1, 3, args.height, args.width), dtype=np.float32)
    cache_x = rng.standard_normal((1, R * tokens_per_frame, DIM), dtype=np.float32)
    query_x = rng.standard_normal((1, tokens_per_frame, DIM), dtype=np.float32)
    results = {}

    encoder, cache_model, query_model = (load(path, "0_1_2") for path in (args.encoder, args.cache, args.query))
    results["encoder, 1 frame"] = time_ms(lambda: encode(encoder, frame), args.runs)
    results[f"cache model, R={R}"] = time_ms(lambda: cache_model.inference(inputs=[cache_x]), args.runs)
    cache = cache_model.inference(inputs=[cache_x])[:-1]  # pose_enc stays on the host
    megabytes = sum(tensor.nbytes for tensor in cache) / 2**20
    results[f"query model, cache inputs fp32 ({megabytes:.0f} MiB)"] = time_ms(
        lambda: query_model.inference(inputs=[query_x, *cache]), args.runs
    )
    inputs_fp16 = [tensor.astype(np.float16) for tensor in (query_x, *cache)]
    results["query model, cache inputs fp16"] = time_ms(lambda: query_model.inference(inputs=inputs_fp16), args.runs)
    # The host's trunk-input sums take about 1 ms and are left out.
    results["per query, cache reused (encode + query model)"] = time_ms(
        lambda: (encode(encoder, frame), query_model.inference(inputs=[query_x, *cache])), args.runs
    )

    def rebuilt():
        tensors = cache_model.inference(inputs=[cache_x])[:-1]
        encode(encoder, frame)
        return query_model.inference(inputs=[query_x, *tensors])

    results["per query, cache rebuilt (cache + encode + query model)"] = time_ms(rebuilt, args.runs)
    for rknn in (encoder, cache_model, query_model):
        rknn.release()
    if args.rest:
        rest = load(args.rest, "0_1_2")
        rest_x = rng.standard_normal((1, (R + 1) * tokens_per_frame, DIM), dtype=np.float32)
        results[f"conditioned rest, N={R + 1}"] = time_ms(lambda: rest.inference(inputs=[rest_x]), args.runs)
        rest.release()
    for name, milliseconds in results.items():
        logger.info("%-58s %7.1f ms", name, milliseconds)


if __name__ == "__main__":
    configure_logging()
    main()
