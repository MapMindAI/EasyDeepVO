"""Export a trained SALAD head to ONNX: `patch_tokens` (B, P, 768) and `class_token` (B, 768), the normalized DINOv3
tokens of the frozen VGGT-μ encoder before encoder_proj -> `descriptor` (B, D), unit length.

The batch is dynamic; P is fixed to the checkpoint's image size (the Sinkhorn masses depend on it). The checkpoint
information (training configuration, encoder_id, epoch, ...) is stored as JSON in the metadata key
`salad_checkpoint`. The file is checked against the PyTorch head in fp32 on random unit tokens.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.logging_utils import configure_logging, get_logger

from .config import TrainConfig
from .model.checkpoint import load_head
from .model.onnx_descriptor import INPUT_NAMES, METADATA_KEY, OnnxDescriptor

logger = get_logger(__name__)

CHECK_BATCH_SIZES = (1, 3, 8)


def export(head: nn.Module, inputs: tuple[torch.Tensor, torch.Tensor], path: Path, info: dict) -> None:
    with torch.no_grad():
        torch.onnx.export(
            head,
            inputs,
            str(path),
            input_names=list(INPUT_NAMES),
            output_names=["descriptor"],
            dynamic_axes={name: {0: "batch"} for name in [*INPUT_NAMES, "descriptor"]},
            opset_version=17,
            dynamo=False,
        )
    model = onnx.load(str(path))
    onnx.helper.set_model_props(model, {METADATA_KEY: json.dumps(info)})
    onnx.save(model, str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="SALAD training checkpoint, e.g. best_r1.pt")
    parser.add_argument("--output", type=Path, help="Default: salad/models/salad_<model>_head.onnx")
    args = parser.parse_args()

    head, info = load_head(args.checkpoint)
    config = TrainConfig(**info["train_config"])
    output = args.output or Path(__file__).parent / "models" / f"salad_{config.model}_head.onnx"
    generator = torch.Generator().manual_seed(0)

    def tokens(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        patch_tokens = torch.randn(batch_size, config.num_patches, 768, generator=generator)
        class_token = torch.randn(batch_size, 768, generator=generator)
        return F.normalize(patch_tokens, dim=-1), F.normalize(class_token, dim=-1)

    output.parent.mkdir(parents=True, exist_ok=True)
    export(head, tokens(2), output, info)
    logger.info("Wrote %s (%.1f MiB)", output, output.stat().st_size / 2**20)

    onnx_head = OnnxDescriptor(output, torch.device("cpu"))
    for batch_size in CHECK_BATCH_SIZES:
        inputs = tokens(batch_size)
        with torch.no_grad():
            reference = head(*inputs).numpy()
        descriptor = onnx_head(*inputs).numpy()
        logger.info(
            "Batch %d: max |difference| to PyTorch %.1e, min cosine %.6f",
            batch_size,
            np.abs(descriptor - reference).max(),
            (descriptor * reference).sum(1).min(),
        )


if __name__ == "__main__":
    configure_logging()
    main()
