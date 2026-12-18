"""Training-free sparse global attention for VGGT-μ, after ASAP-3R (https://arxiv.org/abs/2612.14391).

Dense global attention lets each of the N tokens of all frames attend to all N keys. Here, at each loop step:
1. k-means groups the queries, concatenated over the heads, so the heads share the clusters.
2. Coverage keys, the same patches of every frame spread evenly over its grid, are shared by all queries.
3. Each head scores the other patch keys against each cluster's mean query and keeps the cluster's top keys.
4. Each query attends, with its own query vector, to its cluster's top keys, the coverage keys and the special tokens in
   one softmax. log(beta) is added to the coverage keys' scores, beta being the number of patch keys outside the top
   keys per coverage key, so that they stand for the keys left out.
The N x N scores are never formed. docs/sparse_global_attention.md has the differences from the paper and its code.

Key budget: round(key_budget * N) patch keys per query, a share top_key_ratio of them top keys. The special tokens
(camera and registers, 17 per frame) are always kept, with their own weight, on top of the budget.

Use: install_global_attention(model, GlobalAttentionConfig(mode="sparse")) on a loaded VGGTMu, for one scene per batch.
VGGTMu.query, the map cache, keeps its dense attention.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
import yaml
from vggtmu import VGGTMu
from vggtmu.layers import Attention

MODES = ("dense", "sparse", "hybrid")
# Steps 1/g and 1/g^2 of the R2 low-discrepancy sequence, g the plastic number, and its offset per loop step, so that
# the steps cover different patches. As in ASAP-3R.
R2_STEP = (0.7548776662466927, 0.5698402909980532)
R2_LOOP_STEP_OFFSET = 977
CLUSTERS_PER_BATCH = 8  # clusters of similar size per attention call: bounds the gathered keys and the padding


@dataclass(frozen=True)
class GlobalAttentionConfig:
    mode: str = "dense"  # hybrid: dense up to dense_token_threshold tokens, sparse above
    key_budget: float = 0.25  # patch keys per query, as a fraction of all tokens
    top_key_ratio: float = 0.5  # the share of the budget spent on top keys
    num_clusters: int = 32  # the paper uses 128, on far more tokens
    kmeans_iterations: int = 2
    coverage_weighting: bool = True
    filter_missed_top_keys: bool = False  # no weighting of the coverage keys that rank among a cluster's top keys
    centroid_warm_start: bool = False  # start from the previous loop step's centroids, with half the iterations
    dense_token_threshold: int = 0
    sparse_steps: int | None = None  # only the first loop steps are sparse, the others dense; None: all sparse
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not 0 < self.key_budget <= 1 or not 0 <= self.top_key_ratio <= 1:
            raise ValueError("key_budget must be in (0, 1] and top_key_ratio in [0, 1]")
        if self.num_clusters < 1 or self.kmeans_iterations < 1 or self.dense_token_threshold < 0:
            raise ValueError("num_clusters and kmeans_iterations must be at least 1, dense_token_threshold at least 0")

    @classmethod
    def from_yaml(cls, path: Path) -> "GlobalAttentionConfig":
        """The `global_attention` mapping of a YAML file; missing keys keep their defaults."""
        return cls(**yaml.safe_load(path.read_text(encoding="utf-8"))["global_attention"])

    def is_dense(self, num_tokens: int, loop_step: int) -> bool:
        return (
            self.mode == "dense"
            or (self.mode == "hybrid" and num_tokens <= self.dense_token_threshold)
            or (self.sparse_steps is not None and loop_step >= self.sparse_steps)
        )


class TokenLayout(NamedTuple):
    """Each frame's tokens: special ones, then a rows x columns grid of patches."""

    num_frames: int
    num_special: int
    rows: int
    columns: int


class KeySplit(NamedTuple):
    shared_ids: torch.Tensor  # the special tokens' and coverage keys' token ids, which every query attends to
    is_coverage: torch.Tensor  # which of shared_ids are coverage keys
    candidate_ids: torch.Tensor  # the other patches' token ids, which top keys are picked from
    num_top: int
    num_coverage: int
    num_tail: int  # patch keys that are not top keys, coverage keys included

    def coverage_bias(self) -> torch.Tensor:
        """Added to the shared keys' scores: log(beta) for coverage keys, beta = num_tail per coverage key."""
        return self.is_coverage * math.log(self.num_tail / max(1, self.num_coverage))


def coverage_patches(num_patches: int, rows: int, columns: int, loop_step: int) -> torch.Tensor:
    """num_patches distinct patch ids, the first ones the R2 sequence visits on the grid."""
    count = num_patches
    while True:
        points = torch.arange(count, dtype=torch.float64) + R2_LOOP_STEP_OFFSET * loop_step
        row, column = ((points * step % 1 * size).long() for step, size in zip(R2_STEP, (rows, columns)))
        visited = list(dict.fromkeys((row * columns + column).tolist()))
        if len(visited) >= num_patches:
            return torch.tensor(sorted(visited[:num_patches]), dtype=torch.long)
        count *= 2


@lru_cache(maxsize=256)
def split_keys(
    layout: TokenLayout, key_budget: float, top_key_ratio: float, loop_step: int, device: torch.device
) -> KeySplit:
    num_frames, num_special, rows, columns = layout
    patches_per_frame = rows * columns
    tokens_per_frame = num_special + patches_per_frame
    budget = max(1, round(key_budget * num_frames * tokens_per_frame))
    num_top = int(top_key_ratio * budget)
    coverage_per_frame = min(patches_per_frame, (budget - num_top) // num_frames)
    if top_key_ratio < 1:
        coverage_per_frame = max(1, coverage_per_frame)
    is_shared = torch.zeros(tokens_per_frame, dtype=torch.bool)
    is_shared[:num_special] = True
    is_shared[num_special + coverage_patches(coverage_per_frame, rows, columns, loop_step)] = True
    is_shared = is_shared.repeat(num_frames)
    shared_ids, candidate_ids = torch.nonzero(is_shared)[:, 0], torch.nonzero(~is_shared)[:, 0]
    num_top = min(num_top, len(candidate_ids))
    return KeySplit(
        shared_ids.to(device),
        (shared_ids % tokens_per_frame >= num_special).to(device),
        candidate_ids.to(device),
        num_top,
        num_frames * coverage_per_frame,
        num_frames * patches_per_frame - num_top,
    )


@lru_cache(maxsize=256)
def initial_query_ids(num_queries: int, num_clusters: int, seed: int, device: torch.device) -> torch.Tensor:
    """Random queries to start k-means from; drawn on the CPU, so the same on every device."""
    return torch.randperm(num_queries, generator=torch.Generator().manual_seed(seed))[:num_clusters].to(device)


def assign_to_nearest(points: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    return (points @ centroids.T - centroids.square().sum(-1) / 2).argmax(-1)


def cluster_means(points: torch.Tensor, assignment: torch.Tensor, num_clusters: int) -> tuple[torch.Tensor, ...]:
    """(..., G, C) means of the (..., N, C) points of each cluster, 0 if it is empty, and the (G,) cluster sizes."""
    membership = F.one_hot(assignment, num_clusters).T.to(points.dtype)
    sizes = membership.sum(-1)
    return membership @ points / sizes.clamp_min(1)[:, None], sizes


def cluster_queries(
    points: torch.Tensor, centroids: torch.Tensor, iterations: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """k-means on (N, C) points from (G, C) centroids: each point's cluster and the centroids it was assigned by."""
    for _ in range(iterations):
        means, sizes = cluster_means(points, assign_to_nearest(points, centroids), len(centroids))
        centroids = torch.where(sizes[:, None] > 0, means, centroids)
    return assign_to_nearest(points, centroids), centroids


def select_top_keys(
    q: torch.Tensor, k: torch.Tensor, assignment: torch.Tensor, num_clusters: int, split: KeySplit
) -> tuple[torch.Tensor, ...]:
    """Per head, the candidate keys that score highest on each cluster's mean query.

    Their (heads, G, num_top) token ids and scores, and the (heads, G, D) mean queries."""
    centroids, _ = cluster_means(q, assignment, num_clusters)
    scores, top = (centroids @ k[:, split.candidate_ids].transpose(1, 2)).topk(split.num_top, dim=-1, sorted=False)
    return split.candidate_ids[top], scores, centroids


def filtered_coverage_bias(
    k: torch.Tensor, top_scores: torch.Tensor, centroids: torch.Tensor, split: KeySplit
) -> torch.Tensor:
    """(heads, G, S) coverage_bias per cluster, with the coverage keys that score above the cluster's lowest top key
    counted as top keys: they keep their own weight and beta is taken over the rest."""
    scores = centroids @ k[:, split.shared_ids].transpose(1, 2)
    is_missed = split.is_coverage & (scores > top_scores.amin(-1, keepdim=True))
    is_weighted = split.is_coverage & ~is_missed
    beta = (split.num_tail - is_missed.sum(-1, keepdim=True)) / is_weighted.sum(-1, keepdim=True).clamp_min(1)
    return is_weighted * beta.clamp_min(1).log()  # below 1 only if every coverage key is missed


def batch_queries(assignment: torch.Tensor, num_clusters: int) -> tuple[list[tuple[torch.Tensor, ...]], torch.Tensor]:
    """Batches of clusters of similar size, each as its (g,) cluster ids and (g, n) query ids, with short clusters padded
    by repeating a query; and every query's index in the batches' concatenated rows."""
    order = assignment.argsort(stable=True)
    sizes = assignment.bincount(minlength=num_clusters)
    starts = sizes.cumsum(0) - sizes
    sorted_sizes, by_size = sizes.sort(descending=True, stable=True)
    filled_sizes = [size for size in sorted_sizes.tolist() if size]
    batches, row_starts, next_row = [], torch.empty_like(starts), 0
    for clusters, width in zip(
        by_size[: len(filled_sizes)].split(CLUSTERS_PER_BATCH), filled_sizes[::CLUSTERS_PER_BATCH]
    ):
        offsets = torch.arange(width, device=order.device)
        batches.append((clusters, order[starts[clusters, None] + torch.minimum(offsets, sizes[clusters, None] - 1)]))
        row_starts[clusters] = next_row + width * torch.arange(len(clusters), device=order.device)
        next_row += width * len(clusters)
    rows = torch.empty_like(order)
    rows[order] = torch.arange(len(order), device=order.device) + (row_starts - starts)[assignment[order]]
    return batches, rows


def gather_keys_values(k: torch.Tensor, v: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(heads, N, D) keys and values and (heads, g, K) token ids of each head -> the (heads, g, K, D) selected ones."""
    heads, num_tokens, dim = k.shape
    flat_ids = (ids + num_tokens * torch.arange(heads, device=k.device)[:, None, None]).flatten()
    return tuple(x.reshape(-1, dim).index_select(0, flat_ids).view(*ids.shape, dim) for x in (k, v))


def append_shared_keys(
    top_ids: torch.Tensor, split: KeySplit, shared_bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The key ids and bias clustered_attention takes, from (heads, G, num_top) top keys and the shared keys' bias,
    (heads, G, S) or (1, 1, S)."""
    key_ids = torch.cat([top_ids, split.shared_ids.expand(*top_ids.shape[:2], -1)], dim=-1)
    return key_ids, torch.cat([shared_bias.new_zeros(*shared_bias.shape[:2], split.num_top), shared_bias], dim=-1)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Scaled dot-product attention on (heads, g, n, D) tensors, with the (heads or 1, g or 1, K) bias added to the
    scores of every query of a cluster. PyTorch's memory-efficient kernel needs the 4 dimensions, and would copy a mask
    already expanded over the queries."""
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias[:, :, None])


def clustered_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    assignment: torch.Tensor,
    key_ids: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """(heads, N, D) attention of each query to its cluster's (heads, G, K) keys, with their bias, the same shape or
    (1, 1, K), added."""
    heads, _, dim = q.shape
    batches, rows = batch_queries(assignment, key_ids.shape[1])
    k, v = k.contiguous(), v.contiguous()  # else every batch's gather copies them whole
    outputs = []
    for clusters, query_ids in batches:
        selected_keys_values = gather_keys_values(k, v, key_ids[:, clusters])
        cluster_bias = bias if bias.shape[1] == 1 else bias[:, clusters]
        outputs.append(attend(q[:, query_ids], *selected_keys_values, cluster_bias).reshape(heads, -1, dim))
    return torch.cat(outputs, dim=1)[:, rows]


class SparseGlobalAttention(Attention):
    """vggt-mu's global attention layer, sharing its weights, with the attention operator `config` picks."""

    def __init__(self, dense: Attention, num_special: int, config: GlobalAttentionConfig) -> None:
        torch.nn.Module.__init__(self)
        self.num_heads, self.num_special, self.config = dense.num_heads, num_special, config
        self.qkv, self.proj, self.q_norm, self.k_norm = dense.qkv, dense.proj, dense.q_norm, dense.k_norm
        self.train(dense.training)
        self.grid, self.loop_step, self.centroids = None, 0, None

    def start_run(self, _module, rope_inputs: tuple[int, int]) -> None:
        """Pre-forward hook on the trunk's rope, which runs once before the loop, on the patch grid's size."""
        self.grid, self.loop_step, self.centroids = tuple(map(int, rope_inputs)), 0, None

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        batch, num_tokens, dim = x.shape
        if self.config.is_dense(num_tokens, self.loop_step):
            return super().forward(x, rope)
        if batch != 1:
            raise ValueError(f"sparse global attention runs one scene at a time, got a batch of {batch}")
        q, k, v = (tensor[0] for tensor in self.heads(x, rope))
        out = self.sparse_attention(q, k, v)
        self.loop_step += 1
        return self.proj(out.transpose(0, 1).reshape(1, num_tokens, dim))

    def sparse_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """(heads, N, D) queries, keys and values -> (heads, N, D)."""
        config, num_tokens = self.config, q.shape[1]
        rows, columns = self.grid
        layout = TokenLayout(num_tokens // (self.num_special + rows * columns), self.num_special, rows, columns)
        split = split_keys(layout, config.key_budget, config.top_key_ratio, self.loop_step, q.device)
        shared_bias = split.coverage_bias().to(q.dtype)[None, None]
        if not config.coverage_weighting:
            shared_bias = torch.zeros_like(shared_bias)
        if split.num_top == 0:
            return attend(q[:, None], k[:, None, split.shared_ids], v[:, None, split.shared_ids], shared_bias)[:, 0]
        points = q.transpose(0, 1).flatten(1)
        num_clusters = min(config.num_clusters, num_tokens)
        centroids, iterations = self.centroids, config.kmeans_iterations
        if centroids is None:
            centroids = points[initial_query_ids(num_tokens, num_clusters, config.seed + self.loop_step, q.device)]
        else:
            iterations = max(1, iterations // 2)
        assignment, centroids = cluster_queries(points, centroids, iterations)
        if config.centroid_warm_start:
            self.centroids = centroids
        top_ids, top_scores, centroids = select_top_keys(q, k, assignment, num_clusters, split)
        if config.coverage_weighting and config.filter_missed_top_keys:
            shared_bias = filtered_coverage_bias(k, top_scores, centroids, split).to(q.dtype)
        return clustered_attention(q, k, v, assignment, *append_shared_keys(top_ids, split, shared_bias))


def install_global_attention(model: VGGTMu, config: GlobalAttentionConfig) -> None:
    """Make the model's global attention follow config, in place; call it again to change the config."""
    attention = model.global_block.attn
    if isinstance(attention, SparseGlobalAttention):
        attention.config = config
        return
    model.global_block.attn = SparseGlobalAttention(attention, model.num_special, config)
    model.rope.register_forward_pre_hook(model.global_block.attn.start_run)
