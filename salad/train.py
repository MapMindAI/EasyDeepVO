"""Train a SALAD head on the frozen VGGT-μ encoder with GSV-Cities (official SALAD recipe, frozen backbone).

Each step takes places_per_batch places x images_per_place images (240 by default), runs the encoder without
gradients in chunks of encoder_micro_batch images, then the head, the miner and the loss over the whole batch, and
updates only the head. Validation after every epoch: Recall@1/5/10 on the held-out GSV-Cities places and any
external sets; best_r1.pt tracks the first of them.

Writes to --output-dir: config.yaml, split_manifest.json, train_log.csv, val_log.csv, tensorboard/, last.pt,
best_r1.pt and epoch_<n>.pt (head, optimizer, scheduler, scaler and RNG states; not the VGGT-μ weights).
--resume continues from the end of the last completed epoch.
"""

import argparse
import csv
import math
import random
import time
from collections.abc import Iterator
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from common.logging_utils import configure_logging, get_logger

from .config import TrainConfig, load_config
from .dataset.feature_cache import CachedImages, CachedPlaces, FeatureCache
from .dataset.places import (
    PlaceBatchSampler,
    PlacesDataset,
    build_index,
    internal_val_set,
    load_external_set,
    log_statistics,
    parse_val_set,
    split_places,
    worker_init,
    write_split_manifest,
)
from .model.checkpoint import CHECKPOINT_FORMAT, load_vggtmu
from .model.encoder import EncoderFeatures, SharedEncoder, autocast, encoder_identifier
from .model.head import SaladHead
from .model.loss import MetricLoss, pair_statistics
from .retrieval import RECALL_AT, evaluate_set, image_features

logger = get_logger(__name__)

# Fields that do not change what is learned: they may differ when resuming.
RUNTIME_FIELDS = {
    "encoder_micro_batch",
    "val_batch_size",
    "num_workers",
    "pin_memory",
    "log_every_steps",
    "external_val_sets",
}
OVERRIDES = (("epochs", int), ("encoder_micro_batch", int), ("num_workers", int), ("internal_val_places", int),
             ("precision", str), ("seed", int))  # fmt: skip
TRAIN_LOG_FIELDS = (
    "epoch", "step", "learning_rate", "loss", "positive_similarity", "negative_similarity", "mined_positive_pairs",
    "mined_negative_pairs", "mined_anchor_fraction", "gradient_norm", "images_per_second", "peak_gpu_gib",
    "elapsed_s", "remaining_s",
)  # fmt: skip


def rng_states() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_states(states: dict) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if states["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


def save_checkpoint(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


class CsvLog:
    def __init__(self, path: Path, fields: tuple[str, ...]) -> None:
        new = not path.exists()
        self.file = open(path, "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=fields)
        if new:
            self.writer.writeheader()

    def write(self, row: dict) -> None:
        self.writer.writerow(row)
        self.file.flush()


def write_scalars(board: SummaryWriter, prefix: str, values: dict, step: int) -> None:
    for name, value in values.items():
        if isinstance(value, (int, float)) and math.isfinite(value):
            board.add_scalar(f"{prefix}/{name}", value, step)


def cached_features(
    cache: FeatureCache,
    image_id: dict[str, int],
    config: TrainConfig,
    device: torch.device,
    paths: list[Path],
    timing: dict,
) -> Iterator[EncoderFeatures]:
    """A retrieval.FeatureSource reading the cache instead of running the encoder; image_id maps the cache's paths."""
    ids = [image_id[str(path.relative_to(cache.index.root))] for path in paths]
    loader = DataLoader(CachedImages(cache, ids), batch_size=config.val_batch_size, num_workers=config.num_workers)
    for patch_tokens, class_token in loader:
        yield EncoderFeatures(patch_tokens.to(device).float(), class_token.to(device).float())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="e.g. salad/configs/medium.yaml")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--data-root",
        type=Path,
        help="GSV-Cities folder (Images/, Dataframes/) or places manifest (places.json, or the folder holding it)",
    )
    source.add_argument("--feature-cache", type=Path, help="Output of extract_features: no augmentation")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path, help="last.pt of an interrupted run with the same configuration")
    parser.add_argument(
        "--val-set", action="append", default=[], help="NAME:IMAGE_ROOT:GROUND_TRUTH_DIR, repeatable (SALAD format)"
    )
    for name, kind in OVERRIDES:
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, help="Overrides the configuration file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, **{name: getattr(args, name) for name, _ in OVERRIDES})
    config = replace(config, external_val_sets=config.external_val_sets + [parse_val_set(v) for v in args.val_set])
    device = torch.device(args.device)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False))

    model = load_vggtmu()
    encoder_id = encoder_identifier(model)
    encoder = SharedEncoder(model).to(device)
    encode_images = partial(image_features, encoder, config, device)
    if args.feature_cache:
        cache = FeatureCache(args.feature_cache)
        cache.check(config, encoder_id)
        index, dataset = cache.index, CachedPlaces(cache, config)
        image_id = {path: i for i, path in enumerate(index.image_paths)}
        internal_features = partial(cached_features, cache, image_id, config, device)
        logger.info("Feature cache: %d places, %d images", index.num_places, len(index.image_paths))

        def batch_features(batch) -> EncoderFeatures:
            patch_tokens, class_token = (
                tensor.flatten(0, 1).to(device, non_blocking=True).float() for tensor in batch[:2]
            )
            return EncoderFeatures(patch_tokens, class_token)

    else:
        index = build_index(args.data_root, config.cities, config.min_images_per_place)
        log_statistics(index)
        dataset, internal_features = PlacesDataset(index, config, augment=True), encode_images

        def batch_features(batch) -> EncoderFeatures:
            images = batch[0].flatten(0, 1).to(device, non_blocking=True).float() / 255
            chunks = [encoder.features(chunk) for chunk in images.split(config.encoder_micro_batch)]
            return EncoderFeatures(
                *(torch.cat([getattr(c, name) for c in chunks]) for name in ("patch_tokens", "class_token"))
            )

    train_labels, val_labels, split_id = split_places(index, config.internal_val_places, config.seed)
    val_sets = []
    if len(val_labels):
        write_split_manifest(args.output_dir / "split_manifest.json", index, val_labels, split_id)
        val_sets.append((internal_val_set(index, val_labels), internal_features))
    val_sets += [(load_external_set(**entry), encode_images) for entry in config.external_val_sets]
    if not val_sets:
        logger.warning("No validation set: best_r1.pt will not be written")

    sampler = PlaceBatchSampler(train_labels, index.place_city, config.places_per_batch, config.seed)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        worker_init_fn=worker_init,
        persistent_workers=config.num_workers > 0,
    )
    head_config = config.head_config
    head = SaladHead(head_config).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = config.epochs * len(sampler)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, config.final_lr_factor, total_iters=total_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=config.precision == "fp16")
    metric_loss = MetricLoss(config.loss_alpha, config.loss_beta, config.loss_base, config.miner_epsilon)
    logger.info(
        "SALAD %s: %d-d descriptors, %d trainable parameters, %d frozen VGGT-μ parameters; %d train places, "
        "%d steps of %d x %d images",
        config.model, head_config.descriptor_dim, sum(p.numel() for p in head.parameters()),
        sum(p.numel() for p in model.parameters()), len(train_labels), total_steps, config.places_per_batch,
        config.images_per_place,
    )  # fmt: skip

    start_epoch, global_step, best_r1 = 1, 0, -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved = {k: v for k, v in checkpoint["train_config"].items() if k not in RUNTIME_FIELDS}
        current = {k: v for k, v in asdict(config).items() if k not in RUNTIME_FIELDS}
        if saved != current or checkpoint["encoder_id"] != encoder_id or checkpoint["split_id"] != split_id:
            raise ValueError(f"{args.resume} was trained with another configuration, encoder or split")
        head.load_state_dict(checkpoint["head"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        restore_rng_states(checkpoint["rng"])
        start_epoch, global_step, best_r1 = checkpoint["epoch"] + 1, checkpoint["global_step"], checkpoint["best_r1"]
        logger.info("Resumed after epoch %d, step %d", checkpoint["epoch"], global_step)

    train_log = CsvLog(args.output_dir / "train_log.csv", TRAIN_LOG_FIELDS)
    val_log = CsvLog(args.output_dir / "val_log.csv", ("epoch", "step", "dataset", *(f"R@{k}" for k in RECALL_AT)))
    board = SummaryWriter(str(args.output_dir / "tensorboard"))
    start_time, start_step = time.perf_counter(), global_step

    for epoch in range(start_epoch, config.epochs + 1):
        sampler.set_epoch(epoch)
        head.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        window_start, window_images = time.perf_counter(), 0
        for batch in loader:
            labels = batch[-1].flatten().to(device, non_blocking=True)
            with autocast(device, config.precision):
                features = batch_features(batch)
                descriptors = head(features.patch_tokens, features.class_token)
            loss, pairs = metric_loss(descriptors, labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            global_step += 1
            window_images += len(labels)
            logging = global_step % config.log_every_steps == 0 or global_step == total_steps
            if logging:
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {global_step}")
                scaler.unscale_(optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), math.inf).item()
            scaler.step(optimizer)
            scaler.update()
            learning_rate = scheduler.get_last_lr()[0]
            scheduler.step()

            if logging:
                now = time.perf_counter()
                elapsed = now - start_time
                row = {
                    "epoch": epoch,
                    "step": global_step,
                    "learning_rate": learning_rate,
                    "loss": loss.item(),
                    **pair_statistics(descriptors, pairs),
                    "gradient_norm": gradient_norm,
                    "images_per_second": window_images / (now - window_start),
                    "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0,
                    "elapsed_s": elapsed,
                    "remaining_s": elapsed / (global_step - start_step) * (total_steps - global_step),
                }
                train_log.write(row)
                write_scalars(board, "train", row, global_step)
                logger.info(
                    "epoch %d step %d/%d lr %.2e loss %.4f pos %.3f neg %.3f pairs %d/%d grad %.3f %.0f img/s "
                    "%.1f GiB ETA %.0f min",
                    epoch, global_step, total_steps, learning_rate, row["loss"], row["positive_similarity"],
                    row["negative_similarity"], row["mined_positive_pairs"], row["mined_negative_pairs"],
                    gradient_norm, row["images_per_second"], row["peak_gpu_gib"], row["remaining_s"] / 60,
                )  # fmt: skip
                window_start, window_images = now, 0

        head.eval()
        first_recall_at_1 = None
        for val_set, features_of in val_sets:
            (row,) = evaluate_set(val_set, features_of, {"salad": head}, False, device, config.precision)
            recall = {f"R@{k}": row[f"R@{k}"] for k in RECALL_AT}
            val_log.write({"epoch": epoch, "step": global_step, "dataset": val_set.name, **recall})
            write_scalars(board, f"val/{val_set.name}", recall, global_step)
            logger.info("Validation %s after epoch %d: %s", val_set.name, epoch, recall)
            if first_recall_at_1 is None:
                first_recall_at_1 = recall["R@1"]
        improved = first_recall_at_1 is not None and first_recall_at_1 > best_r1
        if improved:
            best_r1 = first_recall_at_1

        state = {
            "format": CHECKPOINT_FORMAT,
            "head": head.state_dict(),
            "head_config": asdict(head_config),
            "train_config": asdict(config),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_r1": best_r1,
            "rng": rng_states(),
            "encoder_id": encoder_id,
            "split_id": split_id,
        }
        save_checkpoint(args.output_dir / f"epoch_{epoch:03d}.pt", state)
        if improved:
            save_checkpoint(args.output_dir / "best_r1.pt", state)
            logger.info("New best R@1 %.2f", best_r1)
        save_checkpoint(args.output_dir / "last.pt", state)
    board.close()
    logger.info("Done: %s", args.output_dir)


if __name__ == "__main__":
    configure_logging()
    main()
