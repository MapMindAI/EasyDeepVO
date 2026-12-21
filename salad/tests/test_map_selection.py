"""The SALAD strategies of map_frame_selection.py, and that the other strategies ignore them."""

from pathlib import Path

import numpy as np
import pytest

from vggt_mu.map_frame_selection import PRIOR_FREE, SALAD_STRATEGIES, STRATEGIES, MapFrames, Selector


def map_frames() -> MapFrames:
    """20 frames 1 m apart along x, looking along +z, and points in front of them."""
    c2w = np.tile(np.eye(4), (20, 1, 1))
    c2w[:, 0, 3] = np.arange(20.0)
    points = np.stack([np.arange(0, 20, 0.5), np.zeros(40), np.full(40, 5.0)], axis=1)
    frame, point = np.nonzero(np.abs(c2w[:, None, 0, 3] - points[None, :, 0]) < 3)
    K = np.tile(np.array([[100.0, 0, 50], [0, 100, 50], [0, 0, 1]]), (20, 1, 1))
    return MapFrames(Path("."), np.arange(20).astype(str), c2w, K, points, frame, point)


def selector(salad_similarity: np.ndarray | None) -> Selector:
    frames = map_frames()
    prior_c2w = frames.c2w[5].copy()
    similarity = np.cos(np.arange(20.0))
    return Selector(frames, prior_c2w, frames.K[0], (100, 100), similarity, np.random.default_rng(0), salad_similarity)


def test_salad_strategies_are_registered():
    assert set(SALAD_STRATEGIES) <= set(STRATEGIES) and "salad_retrieval" in PRIOR_FREE
    assert {"retrieval", "retrieval_near"} <= set(STRATEGIES)


def test_other_strategies_ignore_salad_similarity():
    salad = np.linspace(1, -1, 20)
    for name, strategy in STRATEGIES.items():
        if name not in SALAD_STRATEGIES:
            assert strategy(selector(None), 4) == strategy(selector(salad), 4), name


def test_salad_retrieval_ranks_by_salad_similarity():
    salad = -np.abs(np.arange(20.0) - 15)  # best at frame 15, far from the prior at frame 5
    assert STRATEGIES["salad_retrieval"](selector(salad), 3) == [15, 14, 16]
    near = STRATEGIES["salad_retrieval_near"](selector(salad), 3)
    assert near == [7, 6, 5]  # the most similar strictly within NEAR_M = 3 m of the prior
