"""Strategies that pick the map frames VGGT-μ localizes a query with, given a rough prior of the query pose.

Every strategy takes a Selector and the number of frames, and returns that many map frame indices, best first (the
first one is the model's gauge frame). Those that use the prior:
- random: uniform among the frames near the prior (NEAR_M, NEAR_DEG); the control.
- nearest: smallest pose distance to the prior, metres + degrees / DEGREES_PER_METRE.
- nearest_spaced: the same, skipping frames within SPACING_M and SPACING_DEG of one already picked.
- covisible: most map points that the frame observes and the prior view should see from a similar direction and distance.
- covisible_spaced: the same with the spacing of nearest_spaced.
- coverage: greedily the frame that adds most to those points' coverage, a point's n-th observation being worth
  2^-(n-1).
- surround: the most covisible frame, then repeatedly the one farthest from those picked among the frames with at least
  SURROUND_OVERLAP of its covisibility: wide baselines around the query.
- retrieval_near: most similar DINOv3 class token among the frames near the prior, spaced.
- salad_retrieval_near: the same with SALAD descriptors (salad/).
Without the prior:
- retrieval: most similar DINOv3 class token in the whole map, spaced.
- salad_retrieval: the same with SALAD descriptors.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

NEAR_M, NEAR_DEG = 3.0, 60.0
DEGREES_PER_METRE = 30.0
SPACING_M, SPACING_DEG = 0.5, 15.0
SURROUND_OVERLAP = 0.4
MAX_DEPTH_M = 20.0
MAX_VIEW_CHANGE_DEG = 45.0
MAX_DISTANCE_RATIO = 2.0


@dataclass
class MapFrames:
    image_dir: Path
    names: np.ndarray  # (M,)
    c2w: np.ndarray  # (M, 4, 4)
    K: np.ndarray  # (M, 3, 3)
    points: np.ndarray  # (P, 3)
    observation_frame: np.ndarray  # (O,) with observation_point: frame sees point
    observation_point: np.ndarray  # (O,)

    @classmethod
    def load(cls, map_dir: Path) -> "MapFrames":
        with np.load(map_dir / "map.npz") as data:
            return cls(image_dir=map_dir / "images", **{name: data[name] for name in data.files})


def pose_distances(poses_c2w: np.ndarray, pose_c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(M,) metres and (M,) degrees between (M, 4, 4) poses and one."""
    cosines = (np.einsum("mij,ij->m", poses_c2w[:, :3, :3], pose_c2w[:3, :3]) - 1) / 2
    distance_m = np.linalg.norm(poses_c2w[:, :3, 3] - pose_c2w[:3, 3], axis=1)
    return distance_m, np.degrees(np.arccos(np.clip(cosines, -1, 1)))


def combined_distance(distance_m: np.ndarray, angle_deg: np.ndarray) -> np.ndarray:
    return distance_m + angle_deg / DEGREES_PER_METRE


def spaced(poses_c2w: np.ndarray, ranking: np.ndarray, count: int) -> list[int]:
    """The first frames of the ranking apart from each other, then the skipped ones if there are too few."""
    picked: list[int] = []
    for index in ranking:
        if len(picked) == count:
            return picked
        distance_m, angle_deg = pose_distances(poses_c2w[picked], poses_c2w[index])
        if not ((distance_m < SPACING_M) & (angle_deg < SPACING_DEG)).any():
            picked.append(int(index))
    return picked + [int(i) for i in ranking if i not in picked][: count - len(picked)]


def keyframes(poses_c2w: np.ndarray, count: int) -> list[int]:
    """count frames spread over the poses by farthest-point sampling, from the first frame."""
    distance, picked = np.full(len(poses_c2w), np.inf), [0]
    while len(picked) < min(count, len(poses_c2w)):
        distance = np.minimum(distance, combined_distance(*pose_distances(poses_c2w, poses_c2w[picked[-1]])))
        picked.append(int(np.argmax(distance)))
    return picked


class Selector:
    """The map, the prior and the descriptors of one query."""

    def __init__(
        self,
        map_frames: MapFrames,
        prior_c2w: np.ndarray,
        query_K: np.ndarray,
        image_size: tuple[int, int],
        similarity: np.ndarray,
        random: np.random.Generator,
        salad_similarity: np.ndarray | None = None,
    ) -> None:
        self.c2w, self.similarity, self.random = map_frames.c2w, similarity, random
        self.salad_similarity = salad_similarity
        distance_m, angle_deg = pose_distances(self.c2w, prior_c2w)
        self.pose_distance = combined_distance(distance_m, angle_deg)
        self.near = (distance_m < NEAR_M) & (angle_deg < NEAR_DEG)
        kept = self._shared_observations(map_frames, prior_c2w, query_K, image_size)
        self.shared_frame, self.shared_point = map_frames.observation_frame[kept], map_frames.observation_point[kept]
        self.num_points = len(map_frames.points)
        self.covisibility = np.bincount(self.shared_frame, minlength=len(self.c2w)).astype(float)

    @staticmethod
    def _shared_observations(
        map_frames: MapFrames, prior_c2w: np.ndarray, query_K: np.ndarray, image_size: tuple[int, int]
    ) -> np.ndarray:
        """(O,) bool: the point projects into the prior view, which sees it from a direction and distance close to the
        observing frame's."""
        width, height = image_size
        rays = map_frames.points - prior_c2w[:3, 3]
        camera = rays @ prior_c2w[:3, :3]
        depth = np.maximum(camera[:, 2], 1e-6)
        pixels = camera[:, :2] / depth[:, None] @ query_K[:2, :2].T + query_K[:2, 2]
        visible = (
            (camera[:, 2] > 0.1) & (depth < MAX_DEPTH_M) & (pixels >= 0).all(1) & (pixels < (width, height)).all(1)
        )
        kept = visible[map_frames.observation_point]
        point, frame = map_frames.observation_point[kept], map_frames.observation_frame[kept]
        map_rays = map_frames.points[point] - map_frames.c2w[frame, :3, 3]
        prior_range, map_range = np.linalg.norm(rays[point], axis=1), np.linalg.norm(map_rays, axis=1)
        cosine = (map_rays * rays[point]).sum(1) / np.maximum(prior_range * map_range, 1e-9)
        ratio = prior_range / np.maximum(map_range, 1e-9)
        kept[kept] = (
            (cosine > np.cos(np.radians(MAX_VIEW_CHANGE_DEG)))
            & (ratio < MAX_DISTANCE_RATIO)
            & (ratio > 1 / MAX_DISTANCE_RATIO)
        )
        return kept

    def ranked(self, score: np.ndarray) -> np.ndarray:
        """All frames, highest score first, ties (frames sharing no point) by pose distance to the prior."""
        return np.lexsort((self.pose_distance, -score))


def random_near(selector: Selector, count: int) -> list[int]:
    near = np.flatnonzero(selector.near)
    if len(near) < count:
        return nearest(selector, count)
    return selector.random.choice(near, count, replace=False).tolist()


def nearest(selector: Selector, count: int) -> list[int]:
    return np.argsort(selector.pose_distance)[:count].tolist()


def nearest_spaced(selector: Selector, count: int) -> list[int]:
    return spaced(selector.c2w, np.argsort(selector.pose_distance), count)


def covisible(selector: Selector, count: int) -> list[int]:
    return selector.ranked(selector.covisibility)[:count].tolist()


def covisible_spaced(selector: Selector, count: int) -> list[int]:
    return spaced(selector.c2w, selector.ranked(selector.covisibility), count)


def coverage(selector: Selector, count: int) -> list[int]:
    point_worth = np.ones(selector.num_points)
    picked: list[int] = []
    for _ in range(count):
        gain = np.bincount(selector.shared_frame, point_worth[selector.shared_point], minlength=len(selector.c2w))
        gain[picked] = -1
        picked.append(int(selector.ranked(gain)[0]))
        point_worth[selector.shared_point[selector.shared_frame == picked[-1]]] /= 2
    return picked


def surround(selector: Selector, count: int) -> list[int]:
    ranking = selector.ranked(selector.covisibility)
    pool = np.flatnonzero(selector.covisibility >= max(1, SURROUND_OVERLAP * selector.covisibility.max()))
    if len(pool) < count:
        return covisible_spaced(selector, count)
    centres = selector.c2w[:, :3, 3]
    picked = [int(ranking[0])]
    while len(picked) < count:
        gap = np.linalg.norm(centres[pool, None] - centres[None, picked], axis=2).min(1)
        gap[np.isin(pool, picked)] = -1
        picked.append(int(pool[gap.argmax()]))
    return picked


def most_similar(selector: Selector, similarity: np.ndarray, count: int, near: bool) -> list[int]:
    return spaced(
        selector.c2w, selector.ranked(np.where(selector.near, similarity, -np.inf) if near else similarity), count
    )


def retrieval(selector: Selector, count: int) -> list[int]:
    return most_similar(selector, selector.similarity, count, near=False)


def retrieval_near(selector: Selector, count: int) -> list[int]:
    return most_similar(selector, selector.similarity, count, near=True)


def salad_retrieval(selector: Selector, count: int) -> list[int]:
    return most_similar(selector, selector.salad_similarity, count, near=False)


def salad_retrieval_near(selector: Selector, count: int) -> list[int]:
    return most_similar(selector, selector.salad_similarity, count, near=True)


STRATEGIES = {
    "random": random_near,
    "nearest": nearest,
    "nearest_spaced": nearest_spaced,
    "covisible": covisible,
    "covisible_spaced": covisible_spaced,
    "coverage": coverage,
    "surround": surround,
    "retrieval_near": retrieval_near,
    "retrieval": retrieval,
    "salad_retrieval_near": salad_retrieval_near,
    "salad_retrieval": salad_retrieval,
}
PRIOR_FREE = ("retrieval", "salad_retrieval")
SALAD_STRATEGIES = ("salad_retrieval_near", "salad_retrieval")
