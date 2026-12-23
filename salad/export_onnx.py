"""Export a trained SALAD head to ONNX: `patch_tokens` (B, P, 768) and `class_token` (B, 768), the normalized DINOv3
tokens of the frozen VGGT-μ encoder before encoder_proj -> `descriptor` (B, D), unit length.

The batch is dynamic; P is fixed to the checkpoint's image size (the Sinkhorn masses depend on it). The checkpoint
information (training configuration, encoder_id, epoch, ...) is stored as JSON in the metadata key
`salad_checkpoint`. The file is checked against the PyTorch head in fp32 on encoder tokens of random images.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from common.logging_utils import configure_logging, get_logger

from .model.checkpoint import load_head, load_vggtmu
from .model.encoder import SharedEncoder
from .model.onnx_descriptor import INPUT_NAMES, METADATA_KEY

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
    train_config = info["train_config"]
    output = args.output or Path(__file__).parent / "models" / f"salad_{train_config['model']}_head.onnx"
    encoder = SharedEncoder(load_vggtmu())
    generator = torch.Generator().manual_seed(0)

    def tokens(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        images = torch.rand(
            batch_size, 3, train_config["image_height"], train_config["image_width"], generator=generator
        )
        features = encoder.features(images)
        return features.patch_tokens, features.class_token

    output.parent.mkdir(parents=True, exist_ok=True)
    export(head, tokens(2), output, info)
    logger.info("Wrote %s (%.1f MiB)", output, output.stat().st_size / 2**20)

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    for batch_size in CHECK_BATCH_SIZES:
        inputs = tokens(batch_size)
        with torch.no_grad():
            reference = head(*inputs).numpy()
        (descriptor,) = session.run(None, dict(zip(INPUT_NAMES, (value.numpy() for value in inputs))))
        logger.info(
            "Batch %d: max |difference| to PyTorch %.1e, min cosine %.6f",
            batch_size,
            np.abs(descriptor - reference).max(),
            (descriptor * reference).sum(1).min(),
        )


if __name__ == "__main__":
    configure_logging()
    main()
