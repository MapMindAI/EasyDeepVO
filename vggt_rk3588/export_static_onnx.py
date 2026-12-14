"""Export VGGT-μ to ONNX at one fixed frame count and image size for the RKNN converter.

The RKNN toolkit needs static shapes and no control flow. Tracing at a fixed shape with the rope sizes as Python
ints leaves only the If nodes of `tile` and `squeeze(-1)`; their conditions are evaluated once at that shape and
replaced by the branch taken, then onnxsim folds the shape arithmetic.

DINOv3's residual stream reaches about 8.5e4 on a few channels, past the fp16 maximum (65504), so the NPU's fp16
gives inf and then NaN. The residual stream is scaled by --encoder-residual-scale (patch embedding, class and storage
tokens, layer scales) with the LayerNorm eps scaled by its square: every LayerNorm output, and so the network's
outputs, stay the same in exact arithmetic.

Encoder block 0's attention scores reach about 7e5 (every other attention layer stays below 1e4). The block's attention
is exported overflow-safe: the scores divided by --block0-score-divisor, minus their row maximum, times the divisor,
then the softmax: exact, as softmax ignores a row shift and scores far below the maximum give 0 either way.

The model's only input is `images`: the conditioning is fixed to none (VO), as constants. Six inputs of shapes
(1, N, 9), (1, N) and (1,) gave inputs-dependent wrong outputs on the board even when they could not affect the result.
The images are one (1, 3, N * H, W) input, the frames stacked top to bottom: rknn-toolkit-lite2 corrupts inputs whose
first (batch) dimension is above 1 (airockchip/rknn-toolkit2#584; here (N, 3, H, W) was permuted in place on every
call). The mean and std normalization is folded into the patch embedding (a 16x16 stride-16 convolution without
padding, so exactly).

Rewrites for NPU speed, all exact in fp32 (profiled with RKNN_LOG_LEVEL=4 on the board):
- The patch embedding runs on the stacked frames (patches never cross a frame boundary) as two 4x4 stride-4
  convolutions, a space-to-depth one with one-hot weights and the projection: RKNN runs a 16x16 stride-16 convolution
  at 9% MAC usage, and unstacking the frames before it was a CPU transpose.
- Encoder RoPE in the channel layout: the qkv projection also outputs rotate_half(q) and rotate_half(k), the cos and
  sin tables are tiled over the heads with cos 1 and sin 0 on the prefix tokens, and the attention scale is folded
  into q's tables. q and k then reach the attention layout through free reshapes, as v does.
- Frame block (qk-norm, RoPE): q and k as (frames * heads, head_dim, 1, tokens), the per-head LayerNorm over that
  channel axis and rotate_half as a 1x1 convolution. RKNN otherwise moves them through two more layouts.
"""

import argparse
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import onnx
import onnxruntime as ort
import onnxsim
import torch

repo_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo_root), str(repo_root / "vggt_mu")]
from common.logging_utils import configure_logging, get_logger  # noqa: E402
from export_onnx import OUTPUT_NAMES, VGGTMuNetwork, random_conditioning  # noqa: E402
from run_vggt_mu_onnx import conditioning_inputs  # noqa: E402
from vggtmu import VGGTMu  # noqa: E402
from vggtmu.conditioning import Conditioning  # noqa: E402
from vggtmu.dinov3 import DINOv3  # noqa: E402
from vggtmu.layers import RopeEmbedding  # noqa: E402

logger = get_logger(__name__)


def inline_static_ifs(model: onnx.ModelProto, feeds: dict[str, np.ndarray]) -> onnx.ModelProto:
    """Replace each If node by the branch its condition takes for these inputs."""
    graph = model.graph
    conditions = [node.input[0] for node in graph.node if node.op_type == "If"]
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    probe.graph.output.extend(onnx.helper.make_empty_tensor_value_info(name) for name in conditions)
    session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    taken = dict(zip(conditions, session.run(conditions, feeds)))
    nodes = []
    for node in graph.node:
        if node.op_type != "If":
            nodes.append(node)
            continue
        branch_name = "then_branch" if taken[node.input[0]] else "else_branch"
        branch = next(attribute.g for attribute in node.attribute if attribute.name == branch_name)
        nodes.extend(branch.node)
        nodes.extend(
            onnx.helper.make_node("Identity", [branch_output.name], [output])
            for branch_output, output in zip(branch.output, node.output)
        )
    del graph.node[:]
    graph.node.extend(nodes)
    return model


@torch.no_grad()
def scale_encoder_residual(encoder: DINOv3, scale: float) -> None:
    """Multiply the encoder's residual stream by scale without changing its normalized output."""
    for parameter in (
        encoder.patch_embed.proj.weight,
        encoder.patch_embed.proj.bias,
        encoder.cls_token,
        encoder.storage_tokens,
        *(gamma for block in encoder.blocks for gamma in (block.ls1.gamma, block.ls2.gamma)),
    ):
        parameter.mul_(scale)
    for norm in (encoder.norm, *(norm for block in encoder.blocks for norm in (block.norm1, block.norm2))):
        norm.eps *= scale**2


def space_to_depth_patch_embed(projection: torch.nn.Conv2d) -> torch.nn.Sequential:
    """A 16x16 stride-16 convolution as a 4x4 stride-4 space-to-depth convolution, then a 4x4 stride-4 one."""
    out_channels, in_channels = projection.weight.shape[:2]
    space_to_depth = torch.nn.Conv2d(in_channels, in_channels * 16, 4, 4, bias=False)
    space_to_depth.weight.data = torch.eye(in_channels * 16).reshape(in_channels * 16, in_channels, 4, 4)
    patches = torch.nn.Conv2d(in_channels * 16, out_channels, 4, 4)
    # weight[o, c, 4 * I + i, 4 * J + j] -> [o, 16 * c + 4 * i + j, I, J]
    weight = projection.weight.data.reshape(out_channels, in_channels, 4, 4, 4, 4)
    patches.weight.data = weight.permute(0, 1, 3, 5, 2, 4).reshape(out_channels, in_channels * 16, 4, 4).contiguous()
    patches.bias.data = projection.bias.data.clone()
    return torch.nn.Sequential(space_to_depth, patches).requires_grad_(False)


def rotate_half_rows(tensor: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Rows of a q or k projection (weight or bias) -> the rows giving rotate_half of its output, per head."""
    halves = tensor.reshape(num_heads, 2, -1, *tensor.shape[1:])
    return torch.cat([-halves[:, 1:], halves[:, :1]], dim=1).reshape(tensor.shape)


def pad_rope(rope: tuple[torch.Tensor, torch.Tensor], num_prefix: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(sin, cos) over the patch tokens -> (cos, sin) over all tokens, the prefix tokens unrotated."""
    sin, cos = rope
    return torch.cat([torch.ones(num_prefix, cos.shape[-1]), cos]), torch.cat(
        [torch.zeros(num_prefix, sin.shape[-1]), sin]
    )


def encoder_attention(
    attention: torch.nn.Module, rope: tuple[torch.Tensor, torch.Tensor], num_prefix: int, score_divisor: float | None
):
    """A forward for a DINOv3 Attention with RoPE in the channel layout (module docstring). With score_divisor, the
    scores are computed overflow-safe (module docstring) instead of by scaled_dot_product_attention."""
    num_heads, dim = attention.num_heads, attention.proj.in_features
    head_dim = dim // num_heads

    def with_rotated(tensor):
        q, k, v = tensor.detach().split(dim)
        return torch.cat([q, k, v, rotate_half_rows(q, num_heads), rotate_half_rows(k, num_heads)])

    qkv = torch.nn.Linear(dim, 5 * dim)
    qkv.weight.data = with_rotated(attention.qkv.weight)
    qkv.bias.data = with_rotated(attention.qkv.bias * attention.qkv.bias_mask)
    qkv.requires_grad_(False)
    cos, sin = (table.tile(1, num_heads) for table in pad_rope(rope, num_prefix))
    q_scale = head_dim**-0.5 / (score_divisor or 1)
    q_cos, q_sin = cos * q_scale, sin * q_scale

    def forward(x, rope=None):
        B, N, C = x.shape
        q, k, v, q_rotated, k_rotated = qkv(x).split(C, dim=-1)
        q, k, v = (
            tensor.reshape(B, N, num_heads, head_dim).transpose(1, 2)
            for tensor in (q * q_cos + q_rotated * q_sin, k * cos + k_rotated * sin, v)
        )
        if score_divisor is None:
            x = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=1.0)
        else:
            scores = q @ k.transpose(-1, -2)
            x = ((scores - scores.amax(dim=-1, keepdim=True)) * score_divisor).softmax(dim=-1) @ v
        return attention.proj(x.transpose(1, 2).reshape(B, N, C))

    return forward


def trunk_attention(attention: torch.nn.Module, rope: tuple[torch.Tensor, torch.Tensor], num_special: int):
    """A forward for the frame block's Attention (qk-norm, RoPE) with q and k in the (B * heads, head_dim, 1, tokens)
    layout (module docstring)."""
    num_heads, head_dim = attention.num_heads, rope[1].shape[-1]
    cos, sin = (table.T[None, :, None] for table in pad_rope(rope, num_special))
    rotate_half = rotate_half_rows(torch.eye(head_dim), 1)[:, :, None, None]  # 1x1 convolution weight

    def heads(t, norm, scale):
        B, N = t.shape[:2]
        t = t.reshape(B, N, num_heads, head_dim).permute(0, 2, 3, 1).reshape(B * num_heads, head_dim, 1, N)
        centered = t - t.mean(dim=1, keepdim=True)
        variance = (centered * centered).mean(dim=1, keepdim=True)
        t = centered / torch.sqrt(variance + norm.eps) * norm.weight[:, None, None] + norm.bias[:, None, None]
        t = t * (cos * scale) + torch.nn.functional.conv2d(t, rotate_half) * (sin * scale)
        return t.reshape(B, num_heads, head_dim, N).transpose(-1, -2)

    def forward(x, rope=None):
        B, N, C = x.shape
        q, k, v = attention.qkv(x).split(C, dim=-1)
        q = heads(q, attention.q_norm, head_dim**-0.5)
        k = heads(k, attention.k_norm, 1.0)
        v = v.reshape(B, N, num_heads, head_dim).transpose(1, 2)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=1.0)
        return attention.proj(x.transpose(1, 2).reshape(B, N, C))

    return forward


def stacked_encode(model: VGGTMu, patch_embed: torch.nn.Module):
    """A VGGTMu.encode taking stack_frames' layout viewed as (1, N, 3, H, W) (UnconditionedNetwork), with the patch
    embedding on the stacked frames and the encoder blocks' RoPE baked in (encoder_attention)."""
    encoder = model.encoder

    def encode(images):
        _, N, _, H, W = images.shape
        x = patch_embed(images.reshape(1, 3, N * H, W))  # (1, C, N * H / 16, W / 16)
        x = x.reshape(x.shape[1], N, -1).permute(1, 2, 0)
        prefix = torch.cat([encoder.cls_token, encoder.storage_tokens], dim=1).expand(N, -1, -1)
        x = torch.cat([prefix, x], dim=1)
        for block in encoder.blocks:
            x = block(x)
        x = encoder.norm(x)[:, prefix.shape[1] :]
        return model.encoder_proj(x)[None]

    return encode


@torch.no_grad()
def fold_normalization_into_patch_embed(model: VGGTMu) -> None:
    """Make the patch embedding take [0, 1] images: conv(W, (x - mean) / std) = conv(W / std, x) - sum(W mean / std)."""
    projection = model.encoder.patch_embed.proj
    mean, std = model.mean.view(1, 3, 1, 1), model.std.view(1, 3, 1, 1)
    projection.bias -= (projection.weight * mean / std).sum(dim=(1, 2, 3))
    projection.weight /= std


def stack_frames(images: np.ndarray) -> np.ndarray:
    """(N, 3, H, W) frames -> the (1, 3, N * H, W) model input."""
    return np.ascontiguousarray(images.transpose(1, 0, 2, 3).reshape(1, 3, -1, images.shape[-1]))


class UnconditionedNetwork(torch.nn.Module):
    """VGGTMuNetwork on stacked frames (stack_frames) and no conditioning."""

    def __init__(self, network: VGGTMuNetwork, frames: int) -> None:
        super().__init__()
        self.network = network
        self.frames = frames
        self.conditioning = [
            torch.from_numpy(value) for value in conditioning_inputs(Conditioning.empty(1, frames)).values()
        ]

    def forward(self, images):
        # Only the shape is per frame: stacked_encode reads the stacked layout back.
        frames = images.reshape(1, self.frames, 3, -1, images.shape[-1])
        return self.network(frames, *self.conditioning)


class EncoderNetwork(torch.nn.Module):
    """The per-frame part: stacked frames (stack_frames) -> encoder tokens (1, N * P, C)."""

    def __init__(self, model: VGGTMu, frames: int) -> None:
        super().__init__()
        self.model = model
        self.frames = frames

    def forward(self, images):
        tokens = self.model.encode(images.reshape(1, self.frames, 3, -1, images.shape[-1]))
        return tokens.reshape(1, -1, tokens.shape[-1])


def trunk_on_input(model: VGGTMu, x: torch.Tensor, steps: int) -> list[torch.Tensor]:
    """VGGTMu.trunk from its first sum, x (N, P, C) = the special tokens, encoder tokens and cond_embed added
    (trunk_input). The frame block's RoPE is baked in (trunk_attention)."""
    N, P, C = x.shape
    ts = torch.linspace(0, 1, steps).tolist() + [1.0]
    count = model.cfg.num_feature_layers
    keep = [round((j + 1) / count * (steps - 1)) for j in range(count)]
    feats = []
    for i in range(steps):
        t = x.new_tensor([[ts[i], ts[i + 1]]])
        frame = model.frame_block(x, t)
        x = model.global_block(frame.reshape(1, N * P, C), t).reshape(N, P, C)
        if i in keep:
            feats.append(torch.cat([frame, x], dim=-1).reshape(1, N, P, 2 * C))
    return feats


def trunk_input(model: VGGTMu, tokens: torch.Tensor, cond_embed: torch.Tensor) -> torch.Tensor:
    """Encoder tokens (1, N, P, C) and cond_embed (1, N, C) -> the conditioned rest's input (1, N * (S + P), C): the
    first frame gets the first camera and register tokens, the others the second."""
    N = tokens.shape[1]
    special = torch.cat([model.camera_token, model.register_token], dim=2)
    special = torch.cat([special[:, :1], special[:, 1:].expand(-1, N - 1, -1, -1)], dim=1)
    return (torch.cat([special, tokens], dim=2) + cond_embed[:, :, None]).flatten(1, 2)


class RestNetwork(UnconditionedNetwork):
    """Everything after the encoder: tokens (1, N * P, C) from EncoderNetwork -> the network outputs."""

    def __init__(self, network: VGGTMuNetwork, frames: int, height: int, width: int) -> None:
        super().__init__(network, frames)
        self.images = torch.zeros(1, frames, 3, height, width)  # only its shape is used

    def forward(self, tokens):
        self.network.model.encode = lambda images: tokens.reshape(1, self.frames, -1, tokens.shape[-1])
        return self.network(self.images, *self.conditioning)


class ConditionedRestNetwork(RestNetwork):
    """The conditioned rest: trunk_input's x (1, N * (S + P), C), summed on the host -> the network outputs."""

    def forward(self, x):
        model = self.network.model
        model.trunk = lambda images, cond_embed, steps: trunk_on_input(
            model, x.reshape(self.frames, -1, x.shape[-1]), steps
        )
        return self.network(self.images, *self.conditioning)


def check_against_original(
    path: Path, part: str, frames: np.ndarray, conditioning: Conditioning, feeds: dict[str, np.ndarray]
) -> None:
    """Fail unless the ONNX gives the unmodified model's outputs on these (1, N, 3, H, W) frames: every rewrite is exact
    in fp32, so this catches a rewrite that no longer matches vggt-mu."""
    original = VGGTMu.from_pretrained().float().eval()
    images = torch.from_numpy(frames)
    with torch.no_grad():
        if part == "encoder":
            expected = [original.encode(images).flatten(1, 2)]
        else:
            inputs = conditioning_inputs(conditioning).values()
            expected = VGGTMuNetwork(original)(images, *(torch.from_numpy(value) for value in inputs))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, feeds)
    # Floored at 1: log_scale is one value and can be near 0. fp32 noise is about 1e-4, a broken rewrite about 1.
    error = max(float(np.abs(a - e.numpy()).max() / max(np.abs(e.numpy()).max(), 1)) for a, e in zip(actual, expected))
    if error > 1e-2:
        raise RuntimeError(f"{path} differs from the original model by {error:.2e} (relative, floored at 1)")
    logger.info("Matches the original model (largest error %.1e, relative, floored at 1)", error)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=144)
    parser.add_argument(
        "--encoder-residual-scale", type=float, default=0.125, help="Keeps the encoder within fp16 range; 1 disables"
    )
    parser.add_argument("--block0-score-divisor", type=float, default=64.0)
    parser.add_argument(
        "--part",
        choices=["full", "encoder", "rest", "conditioned-rest"],
        default="full",
        help="encoder: the per-frame DINOv3 encoder; rest: the trunk and heads on its tokens; conditioned-rest: the "
        "same on trunk_input's x, for known poses and focals (localization)",
    )
    parser.add_argument("--output", type=Path, help="Default: output/vggt_rk3588/vggtmu[_<part>]_n<N>_<H>x<W>.onnx")
    args = parser.parse_args()
    suffix = "" if args.part == "full" else f"_{args.part}"
    output = args.output or Path(f"output/vggt_rk3588/vggtmu{suffix}_n{args.frames}_{args.height}x{args.width}.onnx")
    output.parent.mkdir(parents=True, exist_ok=True)

    model = VGGTMu.from_pretrained().float().eval()
    network = VGGTMuNetwork(model).eval()
    encoder = model.encoder
    scale_encoder_residual(encoder, args.encoder_residual_scale)
    fold_normalization_into_patch_embed(model)
    num_prefix = 1 + encoder.storage_tokens.shape[1]
    with torch.no_grad():
        encoder_rope = encoder.rope_embed(args.height // 16, args.width // 16)
        trunk_rope = model.rope(args.height // 16, args.width // 16)
        for index, block in enumerate(encoder.blocks):
            divisor = args.block0_score_divisor if index == 0 else None
            block.attn.forward = encoder_attention(block.attn, encoder_rope, num_prefix, divisor)
        model.frame_block.attn.forward = trunk_attention(model.frame_block.attn, trunk_rope, model.num_special)
        model.encode = stacked_encode(model, space_to_depth_patch_embed(encoder.patch_embed.proj))
    frames = np.random.rand(1, args.frames, 3, args.height, args.width).astype(np.float32)
    images = stack_frames(frames[0])
    conditioning = Conditioning.empty(1, args.frames)
    if args.part == "full":
        exported, input_name, output_names = UnconditionedNetwork(network, args.frames), "images", OUTPUT_NAMES
    elif args.part == "encoder":
        exported, input_name, output_names = EncoderNetwork(model, args.frames), "images", ["tokens"]
    elif args.part == "rest":
        exported = RestNetwork(network, args.frames, args.height, args.width)
        input_name, output_names = "tokens", OUTPUT_NAMES
        with torch.no_grad():
            images = EncoderNetwork(model, args.frames)(torch.from_numpy(images)).numpy()
    else:
        exported = ConditionedRestNetwork(network, args.frames, args.height, args.width)
        input_name, output_names = "x", OUTPUT_NAMES
        conditioning = random_conditioning(args.frames, args.height, args.width)
        with torch.no_grad():
            tokens = EncoderNetwork(model, args.frames)(torch.from_numpy(images)).reshape(
                1, args.frames, -1, model.cfg.dim
            )
            images = trunk_input(model, tokens, model.conditioner(conditioning)).numpy()
    original_rope_forward = RopeEmbedding.forward

    def static_rope(self, H, W):
        return original_rope_forward(self, int(H), int(W))

    with torch.no_grad(), mock.patch.object(RopeEmbedding, "forward", static_rope):
        torch.onnx.export(
            exported,
            (torch.from_numpy(images),),
            str(output),
            input_names=[input_name],
            output_names=output_names,
            opset_version=17,
            dynamo=False,
        )
    onnx_model, ok = onnxsim.simplify(inline_static_ifs(onnx.load(str(output)), {input_name: images}))
    if not ok:
        raise RuntimeError("onnxsim check failed")
    onnx.save(onnx_model, str(output))
    logger.info("Wrote %s (%d nodes)", output, len(onnx_model.graph.node))
    check_against_original(output, args.part, frames, conditioning, {input_name: images})


if __name__ == "__main__":
    configure_logging()
    main()
