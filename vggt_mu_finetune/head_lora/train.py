"""Fine-tune the camera head and the relative pose head of VGGT-μ with LoRA; the encoder and trunk stay frozen.

    torchrun --nproc-per-node 4 vggt_mu_finetune/head_lora/train.py --name rank8 --data.root <training dataset> \\
        --validation-root <held-out dataset> --metric-poses True

vggt-mu's train.py without the feature distillation, which only reaches the frozen trunk.

Writes to <out-dir>/<name>: config.json, validation.csv, last.pt (adapters and optimizer, resumed from automatically)
and vggtmu.pt (the merged EMA weights with the best validation AUC@3).
"""

import csv
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import tyro
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from vggtmu import VGGTMu
from vggtmu.train.data import Batch, DataConfig, loader
from vggtmu.train.loss import LossConfig, relative_pose_loss, sample_conditioning, scale_loss, target_encoding

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.logging_utils import configure_logging, get_logger  # noqa: E402
from vggt_mu_finetune.dataset_create.vggtmu_dataset import atomic_write  # noqa: E402

try:
    from .adapters import add_adapters, adapter_state, load_adapter_state, merged_state
    from .validation import load_validation_batches, validate
except ImportError:
    from adapters import add_adapters, adapter_state, load_adapter_state, merged_state
    from validation import load_validation_batches, validate

logger = get_logger(__name__)


@dataclass(frozen=True)
class Config:
    name: str
    validation_root: str  # a converted dataset of scenes that are not in data.root
    metric_poses: bool  # the poses of both datasets are in metres: train the metric scale too
    weights: str | None = None  # VGGT-μ weights to start from (default: the released ones)
    rank: int = 8
    alpha: float = 8.0
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    lr: float = 3e-4
    num_steps: int = 20_000
    epoch_steps: int = 1000
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    validate_every: int = 1000  # also the checkpoint interval
    log_every: int = 100
    seed: int = 1337
    out_dir: str = "output/vggt_mu_head_lora"


def sample_steps(step: int, lo: int, hi: int) -> int:
    """Copy of vggt-mu's train.py: lo + Beta(2, 1) * (hi - lo) loop steps, the same on every rank."""
    e = torch.empty(3).exponential_(generator=torch.Generator().manual_seed(0x5EED + step))
    return lo + min(round((e[:2].sum() / e.sum()).item() * (hi - lo)), hi - lo)


def mark_metric(batch: Batch) -> None:
    """Upstream's loader never sets ``metric``; a sequence that mixes scenes has no common scale."""
    batch.metric = batch.group.amax(1) == batch.group.amin(1)


def head_loss(model: nn.Module, batch: Batch, steps: int, cfg: LossConfig) -> tuple[torch.Tensor, dict[str, float]]:
    """vggtmu.train.loss.loss without the feature distillation."""
    cond = sample_conditioning(batch, cfg)
    out = model(batch.images, cond, steps=steps)
    target = target_encoding(batch, cond.scale)
    same = batch.group[:, :, None] == batch.group[:, None, :]
    terms = {
        "pose": relative_pose_loss(out, target, same, cond.known_edges, cfg),
        "scale": scale_loss(out["log_scale"], batch, cond.scale),
    }
    total = cfg.pose_weight * terms["pose"] + cfg.scale_weight * terms["scale"]
    return total, {k: v.item() for k, v in terms.items()}


def main(cfg: Config) -> None:
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(cfg.seed + rank)

    model = VGGTMu.from_pretrained(cfg.weights)
    add_adapters(model, cfg.rank, cfg.alpha)
    model = model.to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    ddp = nn.parallel.DistributedDataParallel(model) if distributed else model
    optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.num_steps)
    scaler = torch.amp.GradScaler(
        init_scale=65536, growth_interval=2000, backoff_factor=1 - 1e-8, growth_factor=1 + 1e-8
    )
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay), use_buffers=True)

    run = Path(cfg.out_dir) / cfg.name
    step, best_auc, reference_log_scale = 0, -1.0, None
    config = json.loads(json.dumps(asdict(cfg)))
    if (run / "last.pt").exists():
        saved = json.loads((run / "config.json").read_text())
        saved["data"]["num_workers"] = cfg.data.num_workers  # may change: it does not affect the training
        if saved != config:
            raise ValueError(f"{run} was started with other settings (config.json); use another --name or --out-dir")
        state = torch.load(run / "last.pt", map_location="cpu")
        load_adapter_state(model, state["model"])
        load_adapter_state(ema, state["ema"])
        for obj, key in ((optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
            obj.load_state_dict(state[key])
        step, best_auc, reference_log_scale = state["step"], state["best_auc"], state["reference_log_scale"]
        if rank == 0:
            logger.info("Resumed %s at step %d", run, step)
    elif rank == 0:
        run.mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text(json.dumps(config, indent=2))
        logger.info("%d trainable parameters", sum(p.numel() for p in parameters))

    data, sampler = loader(cfg.data, rank, world, cfg.seed)
    if rank == 0:
        held_out = load_validation_batches(replace(cfg.data, root=cfg.validation_root))

    def validate_and_save() -> None:
        nonlocal best_auc, reference_log_scale
        metrics, predicted, truth = validate(ema.module, held_out, cfg.loss, device)
        if step == 0:
            reference_log_scale = truth if cfg.metric_poses else predicted
        metrics["scale_error"] = float(np.median(np.abs(np.subtract(predicted, reference_log_scale))))
        logger.info("step %d validation %s", step, " ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
        with open(run / "validation.csv", "w" if step == 0 else "a", newline="") as f:
            writer = csv.DictWriter(f, ["step", *metrics])
            if step == 0:
                writer.writeheader()
            writer.writerow({"step": step, **metrics})
        if metrics["auc_3"] > best_auc:
            best_auc = metrics["auc_3"]
            with atomic_write(run / "vggtmu.pt") as file:
                torch.save(merged_state(ema.module), file)
        state = dict(
            model=adapter_state(model),
            ema=adapter_state(ema),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            step=step,
            best_auc=best_auc,
            reference_log_scale=reference_log_scale,
        )
        with atomic_write(run / "last.pt") as file:
            torch.save(state, file)

    if rank == 0 and step == 0:
        validate_and_save()
    start = time.perf_counter()
    while step < cfg.num_steps:
        sampler.set_epoch(step // cfg.epoch_steps)
        for _, batch in zip(range(cfg.epoch_steps - step % cfg.epoch_steps), data):
            batch = batch.to(device)
            if cfg.metric_poses:
                mark_metric(batch)
            total, terms = head_loss(ddp, batch, sample_steps(step, *model.cfg.train_steps), cfg.loss)
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(parameters, cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            ema.update_parameters(model)
            step += 1
            if rank == 0 and step % cfg.log_every == 0:
                stats = " ".join(f"{k} {v:.4f}" for k, v in terms.items())
                seconds = (time.perf_counter() - start) / cfg.log_every  # with the wait for data
                start = time.perf_counter()
                logger.info("step %d loss %.4f %s grad %.2f %.2f s/step", step, total.item(), stats, grad_norm, seconds)
            if rank == 0 and (step % cfg.validate_every == 0 or step == cfg.num_steps):
                validate_and_save()
                start = time.perf_counter()
            if step >= cfg.num_steps:
                break
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    configure_logging()
    main(tyro.cli(Config))
