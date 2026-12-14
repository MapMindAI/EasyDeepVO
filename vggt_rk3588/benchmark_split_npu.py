"""Time VGGT-μ split into the per-frame encoder and the rest (export_static_onnx.py --part) on the RK3588 NPU, and
check the outputs against make_reference.py's npz.

Encoder: one frame per call, on all cores, on core 0, and as one context per core taking frames from a queue. Rest: on
all cores, on core 0, and on core 0 while encoders run on cores 1 and 2 (a streaming pipeline).

Runs on the board with rknn-toolkit-lite2 and numpy only.
"""

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
from rknnlite.api import RKNNLite

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.logging_utils import configure_logging, get_logger  # noqa: E402

logger = get_logger(__name__)

CORE_MASKS = {
    "0": RKNNLite.NPU_CORE_0,
    "1": RKNNLite.NPU_CORE_1,
    "2": RKNNLite.NPU_CORE_2,
    "0_1_2": RKNNLite.NPU_CORE_0_1_2,
}


def load(model: Path, cores: str) -> RKNNLite:
    rknn = RKNNLite(verbose=False)
    if rknn.load_rknn(str(model)) != 0 or rknn.init_runtime(core_mask=CORE_MASKS[cores]) != 0:
        raise RuntimeError(f"could not load {model} on the NPU")
    return rknn


def encode(rknn: RKNNLite, frame: np.ndarray) -> np.ndarray:
    # rknnlite permutes a 4-D NCHW input in place, so every call gets a fresh copy.
    return rknn.inference(inputs=[frame.copy()], data_format=["nchw"])[0]


def time_ms(function, runs: int, warmup: int = 2) -> float:
    for _ in range(warmup):
        function()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


def encode_in_parallel(contexts: list[RKNNLite], frames: list[np.ndarray]) -> None:
    jobs = queue.Queue()
    for frame in frames:
        jobs.put(frame)

    def worker(rknn):
        while True:
            try:
                frame = jobs.get_nowait()
            except queue.Empty:
                return
            encode(rknn, frame)

    threads = [threading.Thread(target=worker, args=(rknn,)) for rknn in contexts]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("encoder", type=Path, help="One-frame encoder (--part encoder --frames 1)")
    parser.add_argument("rest", type=Path, help="Rest (--part rest) for the reference's frame count")
    parser.add_argument("reference", type=Path)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--save-outputs", type=Path, help="npz of the NPU outputs, for compare_poses.py")
    args = parser.parse_args()

    reference = np.load(args.reference)
    images = reference["input/images"].astype(np.float32)  # (1, 3, N * H, W)
    output_names = [key[len("output/") :] for key in reference.files if key.startswith("output/")]
    frame_count = int(reference["output/pose_enc"].shape[1])
    height = images.shape[2] // frame_count
    frames = [np.ascontiguousarray(images[:, :, i * height : (i + 1) * height]) for i in range(frame_count)]
    results = {}

    for cores in ("0_1_2", "0"):
        encoder = load(args.encoder, cores)
        results[f"encoder, 1 frame, cores {cores}"] = time_ms(lambda: encode(encoder, frames[0]), args.runs)
        if cores == "0_1_2":
            sequential = time_ms(lambda: [encode(encoder, frame) for frame in frames], args.runs)
            results[f"encoder, {frame_count} frames one after another, cores 0_1_2"] = sequential
            tokens = np.concatenate([encode(encoder, frame) for frame in frames], axis=1)
        encoder.release()

    contexts = [load(args.encoder, cores) for cores in ("0", "1", "2")]
    for count in (frame_count, 3 * frame_count):
        batch = [frames[i % frame_count] for i in range(count)]
        results[f"encoder, {count} frames, one context per core"] = time_ms(
            lambda: encode_in_parallel(contexts, batch), args.runs
        )
    for rknn in contexts:
        rknn.release()

    for cores in ("0_1_2", "0"):
        rest = load(args.rest, cores)
        results[f"rest, cores {cores}"] = time_ms(lambda: rest.inference(inputs=[tokens.copy()]), args.runs)
        if cores == "0_1_2":
            outputs = rest.inference(inputs=[tokens.copy()])
        rest.release()

    # Streaming: the rest on core 0 while encoders keep cores 1 and 2 busy. The rest on all cores stalls instead.
    rest = load(args.rest, "0")
    encoders = [load(args.encoder, cores) for cores in ("1", "2")]
    stop, encoded = threading.Event(), [0, 0]

    def keep_encoding(index):
        while not stop.is_set():
            encode(encoders[index], frames[0])
            encoded[index] += 1

    threads = [threading.Thread(target=keep_encoding, args=(index,)) for index in range(2)]
    for thread in threads:
        thread.start()
    rest.inference(inputs=[tokens.copy()])
    encoded[:] = [0, 0]
    start = time.perf_counter()
    rest_ms = time_ms(lambda: rest.inference(inputs=[tokens.copy()]), args.runs, warmup=0)
    elapsed = time.perf_counter() - start
    stop.set()
    for thread in threads:
        thread.join()
    for rknn in (rest, *encoders):
        rknn.release()
    results["rest, core 0, encoders running on cores 1 and 2"] = rest_ms
    results["  meanwhile, encoder per frame on cores 1 and 2"] = 1000 * elapsed / max(sum(encoded), 1)

    for name, milliseconds in results.items():
        logger.info("%-55s %7.1f ms", name, milliseconds)
    npu_outputs = {
        name: np.asarray(value).reshape(reference[f"output/{name}"].shape) for name, value in zip(output_names, outputs)
    }
    for name, value in npu_outputs.items():
        expected = reference[f"output/{name}"]
        error = float(np.abs(value - expected).max() / max(np.abs(expected).max(), 1e-6))
        logger.info("  %s: max |NPU - onnxruntime| = %.1e of max |reference|", name, error)
    if args.save_outputs:
        np.savez(args.save_outputs, **npu_outputs)


if __name__ == "__main__":
    configure_logging()
    main()
