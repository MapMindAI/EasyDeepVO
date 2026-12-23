"""Retrieval evaluation of VGGT-μ descriptors: the DINOv3 class token and patch pooling baselines and SALAD heads.

Descriptors, all L2-normalized and compared by inner product (cosine similarity):
- E0 class_token: the normalized DINOv3 class token (map_frame_selection's retrieval).
- E1 mean_patch: the mean of the DINOv3 patch tokens.
- E2 class_mean_patch: [normalized class token | normalized mean patch token].
- one per --checkpoint: its SALAD head (small, medium or large).
- one per --onnx: a SALAD head exported by salad.export_onnx, in onnxruntime (fp32) on the PyTorch encoder's tokens.

The encoder runs once per image and every method reuses its features. Datasets: the held-out GSV-Cities places of
the first checkpoint's (or ONNX file's) training split (--data-root) and any --val-set in the official SALAD evaluation
format. Search is exact, in query and database chunks to bound memory. Writes <output-dir>/results.csv and summary.md.
"""

import argparse
import csv
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch

from common.logging_utils import configure_logging, get_logger

from .config import TrainConfig
from .dataset.places import build_index, internal_val_set, load_external_set, parse_val_set, split_places
from .model.checkpoint import load_head, load_vggtmu
from .model.encoder import SharedEncoder
from .model.onnx_descriptor import OnnxDescriptor
from .retrieval import evaluate_set, image_features

logger = get_logger(__name__)


def markdown_table(rows: list[dict]) -> str:
    header = list(rows[0])
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(row[name]) for name in header) + " |" for row in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, nargs="*", default=[], help="SALAD checkpoints, e.g. best_r1.pt")
    parser.add_argument("--onnx", type=Path, nargs="*", default=[], help="SALAD heads from salad.export_onnx")
    parser.add_argument(
        "--data-root", type=Path, help="GSV-Cities folder or places manifest, for the held-out places of the split"
    )
    parser.add_argument(
        "--val-set", action="append", default=[], help="NAME:IMAGE_ROOT:GROUND_TRUTH_DIR (SALAD datasets/ format)"
    )
    parser.add_argument("--image-height", type=int, help="Default: the first checkpoint's, else 256")
    parser.add_argument("--image-width", type=int, help="Default: the first checkpoint's, else 224")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], help="Default: the checkpoint's")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--no-baselines", action="store_true", help="Only the SALAD checkpoints")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("output/salad/evaluation"))
    args = parser.parse_args()

    device = torch.device(args.device)
    heads, infos = {}, []
    for path in args.checkpoint:
        head, info = load_head(path)
        name = f"salad_{info['train_config']['model']}"
        name = name if name not in heads else f"{name}_{path.parent.name}"
        heads[name] = head.to(device)
        infos.append(info)
    for path in args.onnx:
        heads[f"onnx_{path.stem}"] = OnnxDescriptor(path, device)
        infos.append(heads[f"onnx_{path.stem}"].info)
    overrides = {"image_height": args.image_height, "image_width": args.image_width, "precision": args.precision}
    config = replace(
        TrainConfig(**infos[0]["train_config"]) if infos else TrainConfig(),
        **{key: value for key, value in overrides.items() if value is not None},
        val_batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    if any(info["train_config"]["image_height"] != config.image_height for info in infos):
        logger.warning("Evaluating at %s, not every checkpoint's training resolution", config.image_size)

    sets = [load_external_set(**parse_val_set(text)) for text in args.val_set]
    if args.data_root:
        index = build_index(args.data_root, config.cities, config.min_images_per_place)
        _, val_labels, split_id = split_places(index, config.internal_val_places, config.seed)
        if infos and infos[0]["split_id"] != split_id:
            logger.warning(
                "Split %s differs from the checkpoint's %s: places may overlap training", split_id, infos[0]["split_id"]
            )
        if len(val_labels):
            sets.insert(0, internal_val_set(index, val_labels))
        else:
            logger.warning("The checkpoint was trained on every GSV-Cities place: no held-out places to evaluate")
    if not sets:
        parser.error("give --data-root (of a run with held-out places) or --val-set")

    encoder = SharedEncoder(load_vggtmu()).to(device)
    features_of = partial(image_features, encoder, config, device)
    rows = []
    for retrieval_set in sets:
        logger.info(
            "%s: %d database, %d queries", retrieval_set.name, len(retrieval_set.database), len(retrieval_set.queries)
        )
        rows += evaluate_set(retrieval_set, features_of, heads, not args.no_baselines, device, config.precision)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = markdown_table(rows)
    (args.output_dir / "summary.md").write_text(table + "\n")
    logger.info("Results in %s\n%s", args.output_dir, table)


if __name__ == "__main__":
    configure_logging()
    main()
