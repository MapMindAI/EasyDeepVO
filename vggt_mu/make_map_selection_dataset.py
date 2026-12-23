"""Build the map-frame selection dataset: map sessions, query sessions and ground-truth query poses in the map frame.

Maps and query images come from the COLMAP exports of CoreMapGlobalMaps; the ground truth from the merges of each query
session into the same version of the map (base map fixed), and the EdgeMap localizer's results from
merge_localization_eval_main logs made on that version too. All poses are camera-to-world in the map's COLMAP frame,
metres.

Writes <output-dir>/:
  maps/<map>/images/NNNNNN.jpg, maps/<map>/map.npz: names (M), c2w (M, 4, 4), K (M, 3, 3), points (P, 3) and the
    observations as pairs observation_frame, observation_point (indices into names and points)
  queries/<session>/images/NNNNNN.jpg
  pairs/<session>_in_<map>.json: map, session and per query frame its image, K, timestamp_ns, gt_c2w and edge_map, the
    localizer's result: outcome (success, wrong = over 1 m or 10 deg off, failed), c2w, translation and rotation
    covariance, errors against gt_c2w, and the map frames global retrieval gave it (indices into names, best first)

Pairs whose map is not in MAP_NAMES are skipped. Needs numpy, protobuf and the environment variable PYPROTO, the
folder of ArSession's generated protos. Dataset description: docs/localization_benchmark_dataset.md.

usage: PYPROTO=<pyproto> python vggt_mu/make_map_selection_dataset.py --localizer-dir <vggtmu_loc_20261209>
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.logging_utils import configure_logging, get_logger  # noqa: E402

sys.path.insert(0, os.environ["PYPROTO"])
from proto import space_map_pb2  # noqa: E402
from proto.internal.ar_session import map_reconstruction_pb2  # noqa: E402

logger = get_logger(__name__)

MAP_NAMES = {
    "2026-08-11-08-51-07_6a7ae0c14b62f20cc6ae516a_0": "S3",
    "2026-08-12-03-36-53_6a7be0f74b62f20cc6ae516e_0": "S5",
    "garden_day_20260716_080819": "C",
}
NUMBER = r"(-?[\d.e+-]+)"


def rotation_wxyz(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def transform(quaternion_wxyz, translation) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_wxyz(*quaternion_wxyz)
    matrix[:3, 3] = translation
    return matrix


def read_pinhole(path: Path) -> np.ndarray:
    data = path.read_bytes()
    count = struct.unpack_from("<Q", data)[0]
    _, model, _, _, fx, fy, cx, cy = struct.unpack_from("<iiQQ4d", data, 8)
    if count != 1 or model != 1:
        raise ValueError(f"{path}: expected one PINHOLE camera")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


def read_images(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(name, c2w, ids of the 3D points it observes), by name."""
    data = path.read_bytes()
    offset, images = 8, []
    for _ in range(struct.unpack_from("<Q", data)[0]):
        values = struct.unpack_from("<i7di", data, offset)
        offset += 64
        end = data.index(b"\0", offset)
        name = data[offset:end].decode()
        count = struct.unpack_from("<Q", data, end + 1)[0]
        points = np.frombuffer(data, [("xy", "<f8", 2), ("id", "<i8")], count, end + 9)["id"]
        offset = end + 9 + 24 * count
        images.append((name, np.linalg.inv(transform(values[1:5], values[5:8])), np.unique(points[points >= 0])))
    return sorted(images, key=lambda image: image[0])


def read_points(path: Path) -> dict[int, tuple]:
    data = path.read_bytes()
    offset, points = 8, {}
    for _ in range(struct.unpack_from("<Q", data)[0]):
        values = struct.unpack_from("<Q3d3BdQ", data, offset)
        points[values[0]] = values[1:4]
        offset += 51 + 8 * values[-1]
    return points


def copy_images(colmap_dir: Path, names: list[str], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = output_dir / Path(name).name
        if not target.exists():
            shutil.copyfile(colmap_dir / "images" / name, target)


def build_map(colmap_dir: Path, output_dir: Path) -> np.ndarray:
    images = read_images(colmap_dir / "sparse/0/images.bin")
    points = read_points(colmap_dir / "sparse/0/points3D.bin")
    index_of = {point_id: index for index, point_id in enumerate(points)}
    c2w = np.stack([pose for _, pose, _ in images])
    copy_images(colmap_dir, [name for name, _, _ in images], output_dir / "images")
    np.savez_compressed(
        output_dir / "map.npz",
        names=np.array([Path(name).name for name, _, _ in images]),
        c2w=c2w,
        K=np.repeat(read_pinhole(colmap_dir / "sparse/0/cameras.bin")[None], len(images), 0),
        points=np.array(list(points.values())),
        observation_frame=np.concatenate([np.full(len(ids), i, np.int32) for i, (_, _, ids) in enumerate(images)]),
        observation_point=np.concatenate([[index_of[i] for i in ids] for _, _, ids in images]).astype(np.int32),
    )
    logger.info("%s: %d map frames, %d points", output_dir.name, len(images), len(points))
    return c2w


def read_message(message, path: str):
    message.ParseFromString(Path(path).read_bytes())
    return message


def merged_poses(path: str) -> dict[int, np.ndarray]:
    """c2w by request frame; the query session's follow the base session's."""
    poses = {}
    for frame in read_message(space_map_pb2.SpaceMap(), path).map_frames:
        if frame.create_space_frame_id.extra_frame_id < 0:
            rotation, translation = frame.pose_in_session.rotation, frame.pose_in_session.translation
            poses[frame.create_space_frame_id.frame_id] = transform(
                (rotation.w, rotation.x, rotation.y, rotation.z), (translation.x, translation.y, translation.z)
            )
    return poses


def rotation_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Degrees, accurate near zero (from the chordal distance)."""
    return float(np.degrees(2 * np.arcsin(min(1.0, np.linalg.norm(a[:3, :3] - b[:3, :3]) / np.sqrt(8)))))


def parse_localizer_log(path: Path) -> dict[int, dict]:
    """The independent run (it comes first): per query frame the retrieved poses and the localized one."""
    results: dict[int, dict] = {}
    text = path.read_text(errors="replace")
    if "Localizing: recent_map" not in text:
        raise ValueError(f"{path}: the independent pass has not finished")
    for line in text.split("Localizing: recent_map")[0].splitlines():
        if match := re.search(r"\[retrieval\] frame (\d+) initial:(.*)$", line):
            entries = [list(map(float, entry.split())) for entry in match[2].split(";") if entry.strip()]
            results.setdefault(int(match[1]), {})["retrieved"] = [
                transform(entry[4:8], entry[1:4]) for entry in entries
            ]
        elif match := re.search(r"\[localized\] frame (\d+): ([^|]*)\|([^|]*)\|(.*)$", line):
            pose = list(map(float, match[2].split()))
            covariances = [np.array(list(map(float, match[i].split()))).reshape(3, 3) for i in (3, 4)]
            results.setdefault(int(match[1]), {})["localized"] = (transform(pose[3:], pose[:3]), *covariances)
    return results


def edge_map_result(result: dict, gt_c2w: np.ndarray, map_c2w: np.ndarray) -> dict:
    retrieved = []
    for pose in result.get("retrieved", []):
        difference = np.abs(map_c2w - pose).max((1, 2))
        if difference.min() > 3e-3:  # EdgeMaps store positions in whole millimetres
            raise ValueError("a retrieved frame is not in the COLMAP map")
        retrieved.append(int(difference.argmin()))
    output = {"outcome": "failed", "retrieved": retrieved}
    if "localized" in result:
        c2w, covariance_t, covariance_r = result["localized"]
        error_t, error_r = float(np.linalg.norm(c2w[:3, 3] - gt_c2w[:3, 3])), rotation_angle(c2w, gt_c2w)
        output |= {
            "outcome": "wrong" if error_t > 1 or error_r > 10 else "success",
            "c2w": c2w.tolist(),
            "translation_covariance": covariance_t.tolist(),
            "rotation_covariance": covariance_r.tolist(),
            "t_m": error_t,
            "r_deg": error_r,
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--localizer-dir", type=Path, required=True, help="Folder of pairs.txt and <pair>/run.log")
    parser.add_argument("--output-dir", type=Path, default=Path("data/vggt_mu_map_selection"))
    args = parser.parse_args()
    maps: dict[str, np.ndarray] = {}
    (args.output_dir / "pairs").mkdir(parents=True, exist_ok=True)
    for line in (args.localizer_dir / "pairs.txt").read_text().splitlines():
        pair, merged, base_map, base_request, query_map, query_request = line.split()
        map_colmap, query_colmap = Path(base_map).parent / "colmap", Path(query_map).parent / "colmap"
        map_name, session = MAP_NAMES.get(map_colmap.parents[1].name), query_colmap.parents[1].name
        if map_name is None:
            logger.info("%s: map %s is not in MAP_NAMES, skipped", pair, map_colmap.parents[1].name)
            continue
        if map_name not in maps:
            maps[map_name] = build_map(map_colmap, args.output_dir / "maps" / map_name)
        map_c2w = maps[map_name]
        poses = merged_poses(merged)
        offset = len(read_message(map_reconstruction_pb2.CreateSpaceRequest(), base_request).frames)
        merged_base = np.stack([poses[i] for i in sorted(poses) if i < offset])
        if merged_base.shape != map_c2w.shape or np.abs(merged_base - map_c2w).max() > 1e-4:
            raise ValueError(f"{pair}: the merge was not made on this version of the map")
        requests = read_message(map_reconstruction_pb2.CreateSpaceRequest(), query_request).frames
        K = read_pinhole(query_colmap / "sparse/0/cameras.bin")
        images = read_images(query_colmap / "sparse/0/images.bin")
        copy_images(query_colmap, [name for name, _, _ in images], args.output_dir / "queries" / session / "images")
        log = args.localizer_dir / pair / "run.log"
        localizer = parse_localizer_log(log)
        queries = []
        for name, _, _ in images:
            frame = int(Path(name).stem)
            gt_c2w = poses[offset + frame]
            queries.append(
                {
                    "query_frame": frame,
                    "image": Path(name).name,
                    "timestamp_ns": requests[frame].timestamp,
                    "K": K.tolist(),
                    "gt_c2w": gt_c2w.tolist(),
                    "edge_map": edge_map_result(localizer.get(frame, {}), gt_c2w, map_c2w),
                }
            )
        (args.output_dir / "pairs" / f"{pair}.json").write_text(
            json.dumps({"map": map_name, "session": session, "queries": queries})
        )
        outcomes = [query["edge_map"]["outcome"] for query in queries]
        counts = {outcome: outcomes.count(outcome) for outcome in ("success", "wrong", "failed")}
        logger.info("%s: %d queries, EdgeMap %s", pair, len(queries), counts)


if __name__ == "__main__":
    configure_logging()
    main()
