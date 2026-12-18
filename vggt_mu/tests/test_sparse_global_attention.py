"""Sparse global attention on random features. Needs torch and vggt-mu; runs on the GPU if there is one.

The comparison with the official code needs https://github.com/ry-lu/asap3r and triton on PYTHONPATH, else it is skipped.
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

pytest.importorskip("vggtmu")
from vggtmu import VGGTMu  # noqa: E402
from vggtmu.layers import Attention  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sparse_global_attention as sparse  # noqa: E402
from sparse_global_attention import GlobalAttentionConfig, SparseGlobalAttention, TokenLayout  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HEADS, HEAD_DIM = 6, 64
LAYOUT = TokenLayout(num_frames=3, num_special=17, rows=9, columns=16)
PATCHES = LAYOUT.rows * LAYOUT.columns
TOKENS = LAYOUT.num_frames * (LAYOUT.num_special + PATCHES)


def features(seed: int = 0) -> torch.Tensor:
    return torch.randn(1, TOKENS, HEADS * HEAD_DIM, generator=torch.Generator().manual_seed(seed)).to(DEVICE)


def peaked_qkv(seed: int = 0) -> list[torch.Tensor]:
    """q, k, v (heads, N, D) where each query attends mostly to a few tokens."""
    k, noise, v = torch.randn(3, HEADS, TOKENS, HEAD_DIM, generator=torch.Generator().manual_seed(seed)).to(DEVICE)
    return [k + 0.5 * noise, k, v]


def make_layers(**config) -> tuple[Attention, SparseGlobalAttention]:
    torch.manual_seed(0)
    dense = Attention(HEADS * HEAD_DIM, HEADS, qk_norm=True).to(DEVICE).eval()
    layer = SparseGlobalAttention(dense, LAYOUT.num_special, GlobalAttentionConfig(**{"mode": "sparse"} | config))
    layer.start_run(None, (LAYOUT.rows, LAYOUT.columns))
    return dense, layer


def make_split(key_budget=0.25) -> sparse.KeySplit:
    return sparse.split_keys(LAYOUT, key_budget, top_key_ratio=0.5, loop_step=0, device=DEVICE)


def make_plan(q, k, split, num_clusters=8):
    points = q.transpose(0, 1).flatten(1)
    centroids = points[sparse.initial_query_ids(TOKENS, num_clusters, 0, DEVICE)]
    assignment, _ = sparse.cluster_queries(points, centroids, 2)
    return assignment, *sparse.select_top_keys(q, k, assignment, num_clusters, split)


@pytest.mark.parametrize("key_budget", [0.5, 0.25, 0.1, 0.05])
@pytest.mark.parametrize("top_key_ratio", [0.0, 0.5, 1.0])
@torch.no_grad()
def test_output_shape(key_budget, top_key_ratio):
    dense, layer = make_layers(key_budget=key_budget, top_key_ratio=top_key_ratio)
    x = features()
    assert layer(x).shape == dense(x).shape
    assert torch.isfinite(layer(x)).all()


@pytest.mark.parametrize("num_clusters", [1, 8, 128])
@pytest.mark.parametrize("top_key_ratio", [0.0, 0.5, 0.9])
@pytest.mark.parametrize("filter_missed_top_keys", [False, True])
@torch.no_grad()
def test_full_budget_is_dense(num_clusters, top_key_ratio, filter_missed_top_keys):
    dense, layer = make_layers(
        key_budget=1.0,
        num_clusters=num_clusters,
        top_key_ratio=top_key_ratio,
        filter_missed_top_keys=filter_missed_top_keys,
    )
    x = features()
    torch.testing.assert_close(layer(x), dense(x), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("key_budget", [1.0, 0.25, 0.05])
def test_selected_keys(key_budget):
    q, k, _ = peaked_qkv()
    split = make_split(key_budget)
    _, top_ids, _, _ = make_plan(q, k, split)
    key_ids, _ = sparse.append_shared_keys(top_ids, split, split.coverage_bias()[None, None])
    assert key_ids.min() >= 0 and key_ids.max() < TOKENS
    ordered = key_ids.sort(-1).values
    assert (ordered[..., 1:] > ordered[..., :-1]).all()  # no duplicates
    is_special = torch.arange(TOKENS, device=DEVICE) % (TOKENS // LAYOUT.num_frames) < LAYOUT.num_special
    assert set(torch.nonzero(is_special)[:, 0].tolist()) <= set(split.shared_ids.tolist())
    patch_keys = key_ids.shape[-1] - int(is_special.sum())
    expected = min(round(key_budget * TOKENS), LAYOUT.num_frames * PATCHES)
    assert expected - LAYOUT.num_frames < patch_keys <= expected


def test_top_keys_score_highest():
    q, k, _ = peaked_qkv()
    split = make_split()
    assignment, top_ids, _, _ = make_plan(q, k, split)
    for cluster in range(top_ids.shape[1]):
        scores = (k @ q[:, assignment == cluster].mean(1)[:, :, None])[..., 0]
        scores[:, split.shared_ids] = -torch.inf
        expected = scores.topk(split.num_top, dim=-1).indices
        assert torch.equal(expected.sort(-1).values, top_ids[:, cluster].sort(-1).values)


def test_coverage_compensation():
    split = make_split(key_budget=0.25)
    budget = round(0.25 * TOKENS)
    coverage_per_frame = (budget - budget // 2) // LAYOUT.num_frames
    beta = (LAYOUT.num_frames * PATCHES - budget // 2) / (LAYOUT.num_frames * coverage_per_frame)
    is_coverage = split.shared_ids % (TOKENS // LAYOUT.num_frames) >= LAYOUT.num_special
    assert int(is_coverage.sum()) == LAYOUT.num_frames * coverage_per_frame
    bias = split.coverage_bias()
    assert bias[is_coverage].tolist() == pytest.approx([math.log(beta)] * int(is_coverage.sum()))
    assert (bias[~is_coverage] == 0).all()
    assert (make_split(key_budget=1.0).coverage_bias() == 0).all()  # every key is there: nothing to make up for


def test_filtered_coverage_compensation():
    """Every cluster's weights add up to the number of patch keys, and top-ranked coverage keys have weight 1."""
    q, k, _ = peaked_qkv()
    split = make_split()
    _, _, top_scores, centroids = make_plan(q, k, split)
    bias = sparse.filtered_coverage_bias(k, top_scores, centroids, split)
    assert (bias[..., ~split.is_coverage] == 0).all()
    weights = bias[..., split.is_coverage].exp().sum(-1) + split.num_top
    torch.testing.assert_close(weights, torch.full_like(weights, LAYOUT.num_frames * PATCHES))
    scores = centroids @ k[:, split.shared_ids[split.is_coverage]].transpose(1, 2)
    assert torch.equal(bias[..., split.is_coverage] == 0, scores > top_scores.amin(-1, keepdim=True))


def test_coverage_is_even():
    rows_columns = sparse.coverage_patches(36, LAYOUT.rows, LAYOUT.columns, loop_step=3)
    assert len(set(rows_columns.tolist())) == 36
    quadrant = (rows_columns // LAYOUT.columns >= 5) * 2 + (rows_columns % LAYOUT.columns >= 8)
    assert quadrant.bincount(minlength=4).min() >= 6  # 8 to 10 if perfectly even
    assert not torch.equal(rows_columns, sparse.coverage_patches(36, LAYOUT.rows, LAYOUT.columns, loop_step=4))


def test_clustered_attention_matches_loop():
    """The batched clusters give what each query gets on its own, with 1 to many queries per cluster and empty ones."""
    q, k, v = peaked_qkv()
    split = make_split()
    random = torch.Generator().manual_seed(0)
    assignment = (torch.rand(TOKENS, generator=random) ** 3 * 20).long().to(DEVICE)
    assignment[assignment == 3] = 4
    top_ids, _, _ = sparse.select_top_keys(q, k, assignment, 20, split)
    key_ids, bias = sparse.append_shared_keys(top_ids, split, split.coverage_bias()[None, None])
    out = sparse.clustered_attention(q, k, v, assignment, key_ids, bias)
    for i in range(0, TOKENS, 7):
        for head in range(HEADS):
            ids = key_ids[head, assignment[i]]
            scores = k[head, ids] @ q[head, i] / math.sqrt(HEAD_DIM) + bias[0, 0]
            weights = torch.softmax(scores, dim=0)
            torch.testing.assert_close(out[head, i], weights @ v[head, ids], atol=1e-5, rtol=1e-4)


@torch.no_grad()
def test_deterministic():
    x = features()
    outputs = [make_layers(num_clusters=16, seed=seed)[1](x) for seed in (0, 0, 1)]
    assert torch.equal(outputs[0], outputs[1])
    assert not torch.equal(outputs[0], outputs[2])


@torch.no_grad()
def test_modes():
    x = features()
    dense, layer = make_layers(mode="dense")
    expected = dense(x)
    assert torch.equal(layer(x), expected)
    layer.config = GlobalAttentionConfig(mode="hybrid", dense_token_threshold=TOKENS)
    assert torch.equal(layer(x), expected)
    layer.config = GlobalAttentionConfig(mode="hybrid", dense_token_threshold=TOKENS - 1)
    assert not torch.equal(layer(x), expected)
    with pytest.raises(ValueError):
        GlobalAttentionConfig(mode="masked")


@torch.no_grad()
def test_sparse_steps():
    dense, layer = make_layers(sparse_steps=1)
    x = features()
    assert not torch.allclose(layer(x), dense(x), atol=1e-3)
    assert torch.equal(layer(x), dense(x)) and torch.equal(layer(x), dense(x))


def test_yaml_defaults_to_dense():
    path = Path(sparse.__file__).with_name("global_attention.yaml")
    assert GlobalAttentionConfig.from_yaml(path) == GlobalAttentionConfig() and GlobalAttentionConfig().mode == "dense"


@torch.no_grad()
def test_in_model():
    """In VGGTMu: same weights, the loop step restarts with each run, warm start shortens k-means after the first step."""
    torch.manual_seed(0)
    model = VGGTMu().to(DEVICE).eval()
    names = list(model.state_dict())
    images = torch.zeros(1, LAYOUT.num_frames, 3, 16 * LAYOUT.rows, 16 * LAYOUT.columns, device=DEVICE)
    tokens = torch.randn(1, LAYOUT.num_frames, PATCHES, model.cfg.dim, device=DEVICE)
    sparse.install_global_attention(model, GlobalAttentionConfig(mode="sparse", centroid_warm_start=True))
    assert list(model.state_dict()) == names
    with mock.patch.object(sparse, "cluster_queries", wraps=sparse.cluster_queries) as cluster_queries:
        first, second = (model(images, tokens=tokens) for _ in range(2))
    assert [call.args[2] for call in cluster_queries.call_args_list] == ([2] + [1] * (model.cfg.steps - 1)) * 2
    assert all(torch.equal(first[name], second[name]) for name in first)


@pytest.mark.parametrize("coverage_weighting", [True, False])
def test_matches_official(coverage_weighting):
    """Same clusters, top keys and beta as ASAP-3R's PyTorch reference from the same coverage keys and starting
    centroids, and the same output once its two refinements of beta, which are not in the paper's Eq. 3, are off."""
    official = pytest.importorskip("asap3r.attention_pytorch")
    q, k, v = peaked_qkv()
    split = make_split(key_budget=0.1)
    generator = torch.Generator(device=DEVICE).manual_seed(official.KMEANS_SEED)
    points = q.transpose(0, 1).flatten(1)
    for size in (TOKENS, official.NUM_CLUSTERS):  # the reference samples points for k-means, then starts from a few
        sample = torch.randperm(TOKENS, generator=generator, device=DEVICE)[:size]
        centroids = points[sample] if size == TOKENS else centroids[sample]
    # The reference's sample is a permutation of all the queries here, so the means are the same.
    assignment, _ = sparse.cluster_queries(points, centroids, official.KMEANS_ITERATIONS)
    assert torch.equal(assignment, official.cluster_queries(points, layer=0))

    top_ids, _, _ = sparse.select_top_keys(q, k, assignment, official.NUM_CLUSTERS, split)
    official_top_ids = official.select_keys(q, k, assignment, split.shared_ids, split.num_top)
    filled = assignment.unique()
    assert torch.equal(top_ids[:, filled].sort(-1).values, official_top_ids[:, filled].sort(-1).values)

    is_exact = ~split.is_coverage
    beta = official.compute_global_beta(TOKENS, split.num_top, is_exact)
    assert split.coverage_bias().exp().max().item() == pytest.approx(beta)
    beta = beta if coverage_weighting else 1.0
    plan = official.AttentionPlan(assignment, top_ids, split.shared_ids, is_exact)
    all_low = SimpleNamespace(log=lambda _: -math.inf)  # tau = inf: beta weights every coverage key
    with (
        mock.patch.object(official, "math", all_low),
        mock.patch.object(official, "compute_query_beta", lambda logits, *_: torch.full_like(logits[:, :1], beta)),
    ):
        expected = official.attend(q, k, v, plan, HEAD_DIM**-0.5).transpose(0, 1)
    out = sparse.clustered_attention(
        q,
        k,
        v,
        assignment,
        *sparse.append_shared_keys(top_ids, split, (split.is_coverage * math.log(beta))[None, None]),
    )
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)
