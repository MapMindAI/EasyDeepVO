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

`--part cache` and `--part query` split the conditioned rest as vggt-mu's ReferenceCache does (`VGGTMu.query`), with
--frames the number of map frames R. The cache model takes the map frames' trunk_input and returns, per loop step, the
global block's keys and values (1, heads * R * (S + P), head_dim), per camera-head block its keys and values
(1, heads * R * S, head_dim), the camera features (1, R, 2C) and pose_enc. The query model takes one frame's
query_input and those tensors (pose_enc aside) and returns its edges to the map frames: rel_pose (1, R, 7) (translation,
quaternion; the fov columns of rel_pose_enc are the map frames'), rel_l_params and rel_conf.
"""

import argparse
import itertools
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
from pytorch_model import load_model  # noqa: E402
from run_vggt_mu_onnx import conditioning_inputs  # noqa: E402
from sparse_global_attention import (  # noqa: E402
    GlobalAttentionConfig,
    KeySplit,
    TokenLayout,
    install_global_attention,
    split_keys,
)
from vggtmu import VGGTMu  # noqa: E402
from vggtmu.conditioning import Conditioning  # noqa: E402
from vggtmu.dinov3 import DINOv3  # noqa: E402
from vggtmu.layers import RopeEmbedding  # noqa: E402
from vggtmu.model import ReferenceCache, VGGTMuConfig  # noqa: E402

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


def coverage_attention(attention: torch.nn.Module, splits: list[KeySplit | None]):
    """A forward for the global block's Attention in which every query attends to the special tokens and coverage keys
    only, splits giving those of each loop step (None: dense): sparse_global_attention.py with top_key_ratio 0.

    The log(beta) bias enters as one more channel, 1 in q and the bias in k, so that RKNN still fuses the attention into
    one operator, and q has its own projection: splitting a joint one made RKNN reshape on the CPU."""
    num_heads, dim = attention.num_heads, attention.proj.in_features
    head_dim = dim // num_heads
    q_projection, kv_projection = torch.nn.Linear(dim, dim), torch.nn.Linear(dim, 2 * dim)
    bias = attention.qkv.bias * attention.qkv.bias_mask
    q_projection.weight.data, kv_projection.weight.data = attention.qkv.weight.detach().split([dim, 2 * dim])
    q_projection.bias.data, kv_projection.bias.data = bias.detach().split([dim, 2 * dim])
    q_projection.requires_grad_(False), kv_projection.requires_grad_(False)
    calls = itertools.cycle(splits)
    dense_forward = attention.forward

    def forward(x, rope=None):
        split = next(calls)
        if split is None:
            return dense_forward(x)
        q = attention.q_norm(q_projection(x).reshape(1, -1, num_heads, head_dim)).transpose(1, 2) * head_dim**-0.5
        k, v = kv_projection(x[:, split.shared_ids]).reshape(1, -1, 2 * num_heads, head_dim).transpose(1, 2).chunk(2, 1)
        k_bias = split.coverage_bias()[None, None, :, None].expand(1, num_heads, -1, 1)
        q, k = torch.cat([q, torch.ones_like(q[..., :1])], dim=-1), torch.cat([attention.k_norm(k), k_bias], dim=-1)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=1.0)
        return attention.proj(x.transpose(1, 2).reshape(1, -1, dim))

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


def trunk_on_input(model: VGGTMu, x: torch.Tensor, steps: int, kv: list | None = None) -> list[torch.Tensor]:
    """VGGTMu.trunk from its first sum, x (N, P, C) = the special tokens, encoder tokens and cond_embed added
    (trunk_input). The frame block's RoPE is baked in (trunk_attention). As VGGTMu.trunk, the global block's keys and
    values at each step are appended to kv if given."""
    N, P, C = x.shape
    ts = torch.linspace(0, 1, steps).tolist() + [1.0]
    count = model.cfg.num_feature_layers
    keep = [round((j + 1) / count * (steps - 1)) for j in range(count)]
    feats = []
    for i in range(steps):
        t = x.new_tensor([[ts[i], ts[i + 1]]])
        frame = model.frame_block(x, t)
        tokens = frame.reshape(1, N * P, C)
        if kv is not None:
            kv.append(model.global_block.kv(tokens))
        x = model.global_block(tokens, t).reshape(N, P, C)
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


def query_input(model: VGGTMu, tokens: torch.Tensor, cond_embed: torch.Tensor | None = None) -> torch.Tensor:
    """One frame's encoder tokens (P, C) -> the query model's input (1, S + P, C): the second camera and register
    tokens, as VGGTMu.query, plus an optional cond_embed (C,) (VGGTMu.query adds none)."""
    special = torch.cat([model.camera_token, model.register_token], dim=2)[0, 1]
    x = torch.cat([special, tokens])
    return (x if cond_embed is None else x + cond_embed)[None]


def query_edges(model: VGGTMu, x: torch.Tensor, cache: ReferenceCache, rope=None) -> dict[str, torch.Tensor]:
    """VGGTMu.query from query_input's x: the frame's edges to the cached frames. rope: None when baked in."""
    steps = model.cfg.steps
    ts = torch.linspace(0, 1, steps).tolist() + [1.0]
    for i in range(steps):
        t = x.new_tensor([[ts[i], ts[i + 1]]])
        frame = model.frame_block(x, t, rope)
        x = model.global_block.query(frame, t, cache.kv[i])
    _, feat = model.camera_head.query(torch.cat([frame, x], dim=-1)[None], model.num_special, cache.head_kv)
    return model.rel_head.query(feat, cache.feat, cache.pose_enc)


@torch.no_grad()
def reference_cache(
    model: VGGTMu, images: torch.Tensor, tokens: torch.Tensor, cond_embed: torch.Tensor
) -> ReferenceCache:
    """The ReferenceCache of map frames (R, 3, H, W) with encoder tokens (R, P, C) and cond_embed (R, C), as
    VGGTMu.forward fills it, in fp32."""
    cache = ReferenceCache(tokens=tokens[None])
    feats = model.trunk(images[None], cond_embed[None], model.cfg.steps, tokens[None], cache.kv)
    cache.pose_enc, cache.feat = model.camera_head(feats[-1], model.num_special, cache.head_kv)
    return cache


@torch.no_grad()
def reference_query(
    model: VGGTMu,
    image: torch.Tensor,
    tokens: torch.Tensor,
    cache: ReferenceCache,
    cond_embed: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """VGGTMu.query of one (3, H, W) frame with encoder tokens (P, C) in fp32, with an optional cond_embed (C,) added."""
    rope = model.rope(image.shape[-2] // 16, image.shape[-1] // 16)
    return query_edges(model, query_input(model, tokens, cond_embed), cache, rope)


def flat_cache(cache: ReferenceCache) -> list[torch.Tensor]:
    """A ReferenceCache as the cache model's outputs: keys and values (1, heads * tokens, head_dim), feat, pose_enc."""
    keys_values = [tensor for pair in cache.kv + cache.head_kv for tensor in pair]
    return [tensor.reshape(1, -1, tensor.shape[-1]) for tensor in keys_values] + [cache.feat, cache.pose_enc]


def cache_names(model: VGGTMu) -> list[str]:
    names = [f"global_{kind}{i}" for i in range(model.cfg.steps) for kind in ("k", "v")]
    names += [f"head_{kind}{i}" for i in range(len(model.camera_head.trunk)) for kind in ("k", "v")]
    return names + ["feat", "pose_enc"]


class CacheNetwork(torch.nn.Module):
    """The map frames' trunk_input (1, R * (S + P), C) -> flat_cache's tensors."""

    def __init__(self, model: VGGTMu, frames: int) -> None:
        super().__init__()
        self.model = model
        self.frames = frames

    def forward(self, x):
        model = self.model
        cache = ReferenceCache()
        feats = trunk_on_input(model, x.reshape(self.frames, -1, x.shape[-1]), model.cfg.steps, cache.kv)
        cache.pose_enc, cache.feat = model.camera_head(feats[-1], model.num_special, cache.head_kv)
        return tuple(flat_cache(cache))


class QueryNetwork(torch.nn.Module):
    """query_input (1, S + P, C) and flat_cache's tensors but pose_enc -> rel_pose, rel_l_params, rel_conf."""

    def __init__(self, model: VGGTMu, frames: int) -> None:
        super().__init__()
        self.model = model
        self.frames = frames

    def forward(self, x, *cache_tensors):
        model = self.model
        steps = model.cfg.steps

        def keys_values(index, heads):
            return tuple(t.reshape(1, heads, -1, t.shape[-1]) for t in cache_tensors[2 * index : 2 * index + 2])

        global_heads, head_heads = model.global_block.attn.num_heads, model.camera_head.trunk[0].attn.num_heads
        cache = ReferenceCache(
            kv=[keys_values(i, global_heads) for i in range(steps)],
            head_kv=[keys_values(steps + i, head_heads) for i in range(len(model.camera_head.trunk))],
            pose_enc=torch.zeros(1, self.frames, 9),  # only its fov columns are read, and they are dropped below
            feat=cache_tensors[-1],
        )
        out = query_edges(model, x, cache)
        return out["rel_pose_enc"][..., :7], out["rel_l_params"], out["rel_conf"]


def original_outputs(
    part: str, frames: np.ndarray, conditioning: Conditioning, steps: int, global_attention: GlobalAttentionConfig
) -> list[np.ndarray]:
    """The outputs of the model without this file's rewrites for a full, encoder or rest part on these (1, N, 3, H, W)
    frames."""
    original = load_model(steps)
    install_global_attention(original, global_attention)
    images = torch.from_numpy(frames)
    with torch.no_grad():
        if part == "encoder":
            return [original.encode(images).flatten(1, 2).numpy()]
        inputs = conditioning_inputs(conditioning).values()
        return [t.numpy() for t in VGGTMuNetwork(original)(images, *(torch.from_numpy(value) for value in inputs))]


def check_against_original(path: Path, feeds: dict[str, np.ndarray], expected: list[np.ndarray]) -> None:
    """Fail unless the ONNX gives the unmodified model's outputs: every rewrite is exact in fp32, so this catches a
    rewrite that no longer matches vggt-mu."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, feeds)
    # Floored at 1: log_scale is one value and can be near 0. fp32 noise is about 1e-4, a broken rewrite about 1.
    error = max(float(np.abs(a - e).max() / max(np.abs(e).max(), 1)) for a, e in zip(actual, expected))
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
        choices=["full", "encoder", "rest", "conditioned-rest", "cache", "query"],
        default="full",
        help="encoder: the per-frame DINOv3 encoder; rest: the trunk and heads on its tokens; conditioned-rest: the "
        "same on trunk_input's x, for known poses and focals (localization); cache and query: the conditioned rest "
        "split as vggt-mu's ReferenceCache, --frames map frames (module docstring)",
    )
    parser.add_argument(
        "--coverage-key-budget",
        type=float,
        help="Global attention to the special tokens and this fraction of all tokens as coverage keys, instead of to all "
        "tokens (full, rest and conditioned-rest parts); approximate, see docs/sparse_global_attention.md",
    )
    parser.add_argument(
        "--coverage-steps", type=int, help="Apply --coverage-key-budget to the first loop steps only (default: all)"
    )
    parser.add_argument("--steps", type=int, default=VGGTMuConfig.steps, help="Loop steps of the trunk")
    parser.add_argument(
        "--output",
        type=Path,
        help="Default: output/vggt_rk3588/vggtmu[_<part>]_n<N>_<H>x<W>[_s<steps>][_coverage<percent>x<steps>].onnx",
    )
    args = parser.parse_args()
    if args.coverage_key_budget and args.part not in ("full", "rest", "conditioned-rest"):
        parser.error("--coverage-key-budget applies to the full, rest and conditioned-rest parts")
    suffix = "" if args.part == "full" else f"_{args.part}"
    steps_suffix = "" if args.steps == VGGTMuConfig.steps else f"_s{args.steps}"
    coverage_steps = args.steps if args.coverage_steps is None else args.coverage_steps
    coverage_suffix, global_attention, cpu = "", GlobalAttentionConfig(), torch.device("cpu")
    if args.coverage_key_budget:
        global_attention = GlobalAttentionConfig(
            "sparse", key_budget=args.coverage_key_budget, top_key_ratio=0.0, sparse_steps=coverage_steps
        )
        coverage_suffix = f"_coverage{100 * args.coverage_key_budget:g}x{coverage_steps}"
    output = args.output or Path(
        f"output/vggt_rk3588/vggtmu{suffix}_n{args.frames}_{args.height}x{args.width}{steps_suffix}{coverage_suffix}.onnx"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    model = load_model(args.steps)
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
        if args.coverage_key_budget:
            layout = TokenLayout(args.frames, model.num_special, args.height // 16, args.width // 16)
            num_tokens = args.frames * (layout.num_special + layout.rows * layout.columns)
            budget, top_key_ratio = global_attention.key_budget, global_attention.top_key_ratio
            splits = [
                None if global_attention.is_dense(num_tokens, i) else split_keys(layout, budget, top_key_ratio, i, cpu)
                for i in range(args.steps)
            ]
            model.global_block.attn.forward = coverage_attention(model.global_block.attn, splits)
        model.encode = stacked_encode(model, space_to_depth_patch_embed(encoder.patch_embed.proj))
    frames = np.random.rand(1, args.frames, 3, args.height, args.width).astype(np.float32)
    images = stack_frames(frames[0])
    output_names = OUTPUT_NAMES
    conditioning = Conditioning.empty(1, args.frames)
    if args.part == "full":
        exported, input_names, inputs = UnconditionedNetwork(network, args.frames), ["images"], [images]
    elif args.part == "encoder":
        exported, input_names, inputs = EncoderNetwork(model, args.frames), ["images"], [images]
        output_names = ["tokens"]
    elif args.part == "rest":
        exported, input_names = RestNetwork(network, args.frames, args.height, args.width), ["tokens"]
        with torch.no_grad():
            inputs = [EncoderNetwork(model, args.frames)(torch.from_numpy(images)).numpy()]
    elif args.part == "conditioned-rest":
        exported, input_names = ConditionedRestNetwork(network, args.frames, args.height, args.width), ["x"]
        conditioning = random_conditioning(args.frames, args.height, args.width)
        with torch.no_grad():
            tokens = EncoderNetwork(model, args.frames)(torch.from_numpy(images)).reshape(
                1, args.frames, -1, model.cfg.dim
            )
            inputs = [trunk_input(model, tokens, model.conditioner(conditioning)).numpy()]
    else:  # cache or query: --frames map frames, then a query frame, checked against vggt-mu's ReferenceCache path
        original = load_model(args.steps)
        all_frames = torch.rand(args.frames + 1, 3, args.height, args.width)
        with torch.no_grad():
            tokens = original.encode(all_frames[None])[0]
            cond_embed = original.conditioner(random_conditioning(args.frames + 1, args.height, args.width))[0]
            cache = reference_cache(original, all_frames[:-1], tokens[:-1], cond_embed[:-1])
            cache_tensors = [t.numpy() for t in flat_cache(cache)]
            names = cache_names(original)
            if args.part == "cache":
                exported, input_names, output_names = CacheNetwork(model, args.frames), ["x"], names
                inputs = [trunk_input(original, tokens[None, :-1], cond_embed[None, :-1]).numpy()]
                expected = cache_tensors
            else:
                exported, input_names = QueryNetwork(model, args.frames), ["x", *names[:-1]]
                output_names = ["rel_pose", "rel_l_params", "rel_conf"]
                inputs = [query_input(original, tokens[-1], cond_embed[-1]).numpy(), *cache_tensors[:-1]]
                out = reference_query(original, all_frames[-1], tokens[-1], cache, cond_embed[-1])
                expected = [out["rel_pose_enc"][..., :7].numpy(), out["rel_l_params"].numpy(), out["rel_conf"].numpy()]
    if args.part not in ("cache", "query"):
        expected = original_outputs(args.part, frames, conditioning, args.steps, global_attention)
    feeds = dict(zip(input_names, inputs))
    original_rope_forward = RopeEmbedding.forward

    def static_rope(self, H, W):
        return original_rope_forward(self, int(H), int(W))

    with torch.no_grad(), mock.patch.object(RopeEmbedding, "forward", static_rope):
        torch.onnx.export(
            exported,
            tuple(torch.from_numpy(value) for value in inputs),
            str(output),
            input_names=input_names,
            output_names=output_names,
            opset_version=17,
            dynamo=False,
        )
    onnx_model, ok = onnxsim.simplify(inline_static_ifs(onnx.load(str(output)), feeds))
    if not ok:
        raise RuntimeError("onnxsim check failed")
    onnx.save(onnx_model, str(output))
    logger.info("Wrote %s (%d nodes)", output, len(onnx_model.graph.node))
    check_against_original(output, feeds, expected)


if __name__ == "__main__":
    configure_logging()
    main()
