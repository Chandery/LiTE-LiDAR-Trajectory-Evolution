from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Tuple

import click
import numpy as np
from scipy.spatial import cKDTree

from trajsculpt.data.geometry import GEOMETRY_SCHEMA_VERSION, cloud_signature, geometry_sidecar_path
from trajsculpt.tools.precompute_trajectory import parse_sequences


KEYPOINT_COUNT = 512
EDGES_PER_KIND = 4
ANGLE_COUNT_PER_KEYPOINT = 2


def _voxel_representatives(points: np.ndarray, voxel_size: float) -> np.ndarray:
    coordinates = np.floor(points / float(voxel_size)).astype(np.int64)
    _, first = np.unique(coordinates, axis=0, return_index=True)
    return points[np.sort(first)]


def _pca_iss_candidates(
    points: np.ndarray,
    voxel_size: float,
    neighbors: int,
    maximum: int,
) -> Tuple[np.ndarray, np.ndarray]:
    candidates = _voxel_representatives(points, voxel_size)
    if len(candidates) > maximum:
        indices = np.linspace(0, len(candidates) - 1, maximum).round().astype(np.int64)
        candidates = candidates[indices]
    k = min(int(neighbors), len(points))
    neighbor_indices = cKDTree(points).query(candidates, k=k, workers=1)[1]
    neighborhoods = points[neighbor_indices]
    centered = neighborhoods - neighborhoods.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", centered, centered) / max(k - 1, 1)
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    # ISS/PCA saliency: 3-D corner response, high only when all axes carry structure.
    saliency = eigenvalues[:, 0] / np.maximum(eigenvalues[:, 2], 1e-8)
    return candidates.astype(np.float32), saliency.astype(np.float32)


def _select_keypoints(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected_points = []
    selected_scores = []
    selected_scales = []
    for scale_index, (voxel_size, neighbors) in enumerate(((0.12, 24), (0.35, 64))):
        candidates, scores = _pca_iss_candidates(points, voxel_size, neighbors, 8192)
        order = np.lexsort((np.arange(len(scores)), -scores))[: KEYPOINT_COUNT // 2]
        selected_points.append(candidates[order])
        selected_scores.append(scores[order])
        selected_scales.append(np.full(len(order), scale_index, dtype=np.int64))
    keypoints = np.concatenate(selected_points, axis=0)
    saliency = np.concatenate(selected_scores, axis=0)
    scales = np.concatenate(selected_scales, axis=0)
    if len(keypoints) != KEYPOINT_COUNT:
        raise RuntimeError("Geometry keypoint selection did not produce exactly 512 points")
    saliency = saliency / max(float(saliency.max()), 1e-8)
    return keypoints.astype(np.float32), saliency.astype(np.float32), scales


def _structure_graph(keypoints: np.ndarray):
    tree = cKDTree(keypoints)
    distances, neighbors = tree.query(keypoints, k=min(96, len(keypoints)))
    edge_index = np.zeros((KEYPOINT_COUNT * 8, 2), dtype=np.int64)
    edge_length = np.zeros(KEYPOINT_COUNT * 8, dtype=np.float32)
    edge_kind = np.zeros(KEYPOINT_COUNT * 8, dtype=np.int64)
    edge_valid = np.zeros(KEYPOINT_COUNT * 8, dtype=np.bool_)
    angle_index = np.zeros((KEYPOINT_COUNT * ANGLE_COUNT_PER_KEYPOINT, 3), dtype=np.int64)
    angle_cosine = np.zeros(KEYPOINT_COUNT * ANGLE_COUNT_PER_KEYPOINT, dtype=np.float32)
    angle_valid = np.zeros(KEYPOINT_COUNT * ANGLE_COUNT_PER_KEYPOINT, dtype=np.bool_)

    for center in range(KEYPOINT_COUNT):
        local = [int(index) for distance, index in zip(distances[center], neighbors[center]) if 1e-6 < distance <= 1.0]
        structural = [int(index) for distance, index in zip(distances[center], neighbors[center]) if 1.0 < distance <= 5.0]
        for kind, selected in enumerate((local[:EDGES_PER_KIND], structural[:EDGES_PER_KIND])):
            for kind_slot in range(EDGES_PER_KIND):
                slot = kind * EDGES_PER_KIND + kind_slot
                row = center * 8 + slot
                endpoint = selected[kind_slot] if kind_slot < len(selected) else center
                edge_index[row] = (center, endpoint)
                edge_kind[row] = kind
                if kind_slot < len(selected):
                    edge_valid[row] = True
                    edge_length[row] = np.linalg.norm(keypoints[center] - keypoints[endpoint])

        candidates = local[:4] + structural[:4]
        pairs = []
        for first_offset, first in enumerate(candidates):
            first_vector = keypoints[first] - keypoints[center]
            for second in candidates[first_offset + 1 :]:
                second_vector = keypoints[second] - keypoints[center]
                denominator = np.linalg.norm(first_vector) * np.linalg.norm(second_vector)
                if denominator <= 1e-6:
                    continue
                cosine = float(np.dot(first_vector, second_vector) / denominator)
                if abs(cosine) < 0.985:
                    pairs.append((first, second, cosine))
        pairs.sort(key=lambda item: (abs(item[2]), item[0], item[1]))
        for slot, pair in enumerate(pairs[:ANGLE_COUNT_PER_KEYPOINT]):
            row = center * ANGLE_COUNT_PER_KEYPOINT + slot
            angle_index[row] = (center, pair[0], pair[1])
            angle_cosine[row] = pair[2]
            angle_valid[row] = True
    return edge_index, edge_length, edge_kind, edge_valid, angle_index, angle_cosine, angle_valid


def build_geometry_sidecar(points: np.ndarray) -> dict[str, np.ndarray]:
    points = np.asarray(points, dtype=np.float32)
    keypoints, saliency, scales = _select_keypoints(points)
    graph = _structure_graph(keypoints)
    count, coordinate_sum, square_sum = cloud_signature(points)
    return {
        "schema_version": np.asarray(GEOMETRY_SCHEMA_VERSION, dtype=np.int64),
        "source_point_count": np.asarray(count, dtype=np.int64),
        "source_coordinate_sum": coordinate_sum,
        "source_square_sum": np.asarray(square_sum, dtype=np.float64),
        "keypoints": keypoints,
        "saliency": saliency,
        "keypoint_scale": scales,
        "edge_index": graph[0],
        "edge_length": graph[1],
        "edge_kind": graph[2],
        "edge_valid": graph[3],
        "angle_index": graph[4],
        "angle_cosine": graph[5],
        "angle_valid": graph[6],
    }


@click.command()
@click.option("--base-cache-dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--output-dir", required=True, type=click.Path(file_okay=False))
@click.option("--sequences", default="00-10", show_default=True)
@click.option("--max-frames", type=int, default=None)
@click.option("--overwrite", is_flag=True)
def main(base_cache_dir: str, output_dir: str, sequences: str, max_frames: int | None, overwrite: bool):
    """Build deterministic dual-scale ISS/PCA geometry sidecars from pcd_full."""
    base_root = Path(base_cache_dir)
    output_root = Path(output_dir)
    records = []
    for sequence in parse_sequences(sequences):
        paths = sorted((base_root / ("seq_%s" % sequence)).glob("*_base.npz"))
        if max_frames is not None:
            paths = paths[: int(max_frames)]
        for source in paths:
            frame = source.name[: -len("_base.npz")]
            destination = geometry_sidecar_path(output_root, sequence, frame)
            if destination.exists() and not overwrite:
                continue
            started = time.time()
            with np.load(source) as data:
                payload = build_geometry_sidecar(np.asarray(data["pcd_full"], dtype=np.float32))
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination, **payload)
            record = {
                "sequence": sequence,
                "frame": frame,
                "source": str(source),
                "sidecar": str(destination),
                "schema_version": GEOMETRY_SCHEMA_VERSION,
                "seconds": round(time.time() - started, 3),
            }
            records.append(record)
            click.echo(json.dumps(record, sort_keys=True))
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = output_root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in records), encoding="utf-8")
    click.echo(json.dumps({"output_dir": str(output_root), "written": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
