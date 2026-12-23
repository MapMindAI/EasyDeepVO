"""Descriptors of retrieval sets, exact inner-product search and Recall@k, shared by training and evaluation."""

import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import TrainConfig
from .dataset.places import ImageList, RetrievalSet, worker_init
from .model.encoder import EncoderFeatures, SharedEncoder, autocast
from .model.head import SaladHead
from .model.onnx_descriptor import OnnxDescriptor

RECALL_AT = (1, 5, 10)

# (paths, timing) -> encoder features of the paths in order; adds the encoder time to timing["encoder"].
FeatureSource = Callable[[list[Path], dict], Iterator[EncoderFeatures]]


def baseline_descriptors(features: EncoderFeatures) -> dict[str, torch.Tensor]:
    class_token = F.normalize(features.class_token.float(), dim=1)
    mean_patch = F.normalize(features.patch_tokens.float().mean(1), dim=1)
    return {
        "class_token": class_token,
        "mean_patch": mean_patch,
        "class_mean_patch": F.normalize(torch.cat([class_token, mean_patch], dim=1), dim=1),
    }


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def image_features(
    encoder: SharedEncoder, config: TrainConfig, device: torch.device, paths: list[Path], timing: dict | None
) -> Iterator[EncoderFeatures]:
    """Encoder features of the images in batches of val_batch_size; with timing, adds the encoder time to
    timing["encoder"] (synchronizing the device per batch)."""
    loader = DataLoader(
        ImageList(paths, config),
        batch_size=config.val_batch_size,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        worker_init_fn=worker_init,
    )
    for images, _ in loader:
        images = images.to(device, non_blocking=True).float() / 255
        if timing is not None:
            synchronize(device)
            start = time.perf_counter()
        with autocast(device, config.precision):
            features = encoder.features(images)
        if timing is not None:
            synchronize(device)
            timing["encoder"] = timing.get("encoder", 0.0) + time.perf_counter() - start
        yield features


@torch.no_grad()
def describe(
    features: Iterator[EncoderFeatures],
    heads: dict[str, SaladHead | OnnxDescriptor],
    with_baselines: bool,
    device: torch.device,
    precision: str,
    timing: dict[str, float],
) -> dict[str, torch.Tensor]:
    """(N, D) fp32 descriptors on the host per method; adds each head's time to timing[name]."""
    outputs: dict[str, list[torch.Tensor]] = {}
    for batch in features:
        if with_baselines:
            for name, descriptor in baseline_descriptors(batch).items():
                outputs.setdefault(name, []).append(descriptor.cpu())
        for name, head in heads.items():
            synchronize(device)
            start = time.perf_counter()
            with autocast(device, precision):
                descriptor = head.describe(batch)
            synchronize(device)
            timing[name] = timing.get(name, 0.0) + time.perf_counter() - start
            outputs.setdefault(name, []).append(descriptor.float().cpu())
    return {name: torch.cat(chunks) for name, chunks in outputs.items()}


@torch.no_grad()
def search(
    queries: torch.Tensor, database: torch.Tensor, k: int, device: torch.device, chunk: int = 4096
) -> torch.Tensor:
    """(Q, k) database indices by decreasing inner product, exact, holding at most chunk x chunk scores."""
    k = min(k, len(database))
    results = []
    for query_start in range(0, len(queries), chunk):
        query = queries[query_start : query_start + chunk].to(device)
        best_scores = torch.full((len(query), 0), -torch.inf, device=device)
        best_indices = torch.zeros((len(query), 0), dtype=torch.long, device=device)
        for database_start in range(0, len(database), chunk):
            scores = query @ database[database_start : database_start + chunk].to(device).T
            scores, indices = scores.topk(min(k, scores.shape[1]), dim=1)
            best_scores, order = torch.cat([best_scores, scores], 1).topk(
                min(k, best_scores.shape[1] + scores.shape[1]), dim=1
            )
            best_indices = torch.cat([best_indices, indices + database_start], 1).gather(1, order)
        results.append(best_indices.cpu())
    return torch.cat(results)


def recalls(predictions: torch.Tensor, positives: list[np.ndarray], ks=RECALL_AT) -> dict[int, float]:
    """Share of queries with a positive among their first k predictions."""
    hits = np.array([np.isin(prediction, positive) for prediction, positive in zip(predictions.numpy(), positives)])
    first_hit = np.where(hits.any(1), hits.argmax(1), np.inf)
    return {k: float(np.mean(first_hit < k)) for k in ks}


def evaluate_set(
    retrieval_set: RetrievalSet,
    features_of: FeatureSource,
    heads: dict[str, SaladHead | OnnxDescriptor],
    with_baselines: bool,
    device: torch.device,
    precision: str,
) -> list[dict]:
    """One row per method: recalls, descriptor size, times per image (ms) and the search time."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timing: dict[str, float] = {}
    paths = retrieval_set.database + retrieval_set.queries
    descriptors = describe(features_of(paths, timing), heads, with_baselines, device, precision, timing)
    peak_memory = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else float("nan")
    rows = []
    for name, descriptor in descriptors.items():
        database, queries = descriptor[: len(retrieval_set.database)], descriptor[len(retrieval_set.database) :]
        synchronize(device)
        start = time.perf_counter()
        predictions = search(queries, database, max(RECALL_AT), device)
        synchronize(device)
        search_s = time.perf_counter() - start
        recall = recalls(predictions, retrieval_set.positives)
        rows.append(
            {
                "dataset": retrieval_set.name,
                "method": name,
                "queries": len(queries),
                "database": len(database),
                **{f"R@{k}": round(100 * value, 2) for k, value in recall.items()},
                "dimension": descriptor.shape[1],
                "bytes_per_image_fp32": 4 * descriptor.shape[1],
                "encoder_ms": round(1000 * timing.get("encoder", float("nan")) / len(paths), 3),
                "head_ms": round(1000 * timing.get(name, 0.0) / len(paths), 3),
                "search_s": round(search_s, 3),
                "peak_gpu_gib": round(peak_memory, 3),
            }
        )
    return rows
