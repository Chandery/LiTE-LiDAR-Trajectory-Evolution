from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


DEFAULT_IOU_VOXEL_SIZES = (0.5, 0.2, 0.1)
DEFAULT_DISTANCE_HIT_THRESHOLDS = (0.05, 0.1, 0.2, 0.5)


def filter_range(points: np.ndarray, max_range: float) -> np.ndarray:
    value = np.asarray(points, dtype=np.float32)
    return value[np.linalg.norm(value, axis=1) < float(max_range)]


def chamfer_distance(prediction: np.ndarray, reference: np.ndarray, max_range: float, workers: int = 1) -> float:
    prediction = filter_range(prediction, max_range)
    reference = filter_range(reference, max_range)
    if prediction.size == 0 or reference.size == 0:
        return float("nan")
    pred_to_ref = cKDTree(reference).query(prediction, k=1, workers=int(workers))[0].mean()
    ref_to_pred = cKDTree(prediction).query(reference, k=1, workers=int(workers))[0].mean()
    return float((pred_to_ref + ref_to_pred) / 2.0)


def directional_chamfer(
    prediction: np.ndarray,
    reference: np.ndarray,
    max_range: float,
    workers: int = 1,
) -> Tuple[float, float]:
    prediction = filter_range(prediction, max_range)
    reference = filter_range(reference, max_range)
    if prediction.size == 0 or reference.size == 0:
        return float("nan"), float("nan")
    pred_to_ref = cKDTree(reference).query(prediction, k=1, workers=int(workers))[0].mean()
    ref_to_pred = cKDTree(prediction).query(reference, k=1, workers=int(workers))[0].mean()
    return float(pred_to_ref), float(ref_to_pred)


def directional_distance_statistics(
    prediction: np.ndarray,
    reference: np.ndarray,
    max_range: float,
    workers: int = 1,
) -> Dict[str, float]:
    """Return directional means, quantiles, and close-surface hit fractions."""
    prediction = filter_range(prediction, max_range)
    reference = filter_range(reference, max_range)
    if prediction.size == 0 or reference.size == 0:
        return {}
    distances = {
        "pred_to_gt": cKDTree(reference).query(
            prediction, k=1, workers=int(workers)
        )[0],
        "gt_to_pred": cKDTree(prediction).query(
            reference, k=1, workers=int(workers)
        )[0],
    }
    result: Dict[str, float] = {}
    for direction, values in distances.items():
        result[direction + "/mean"] = float(values.mean())
        for percentile in (50, 75, 90, 95, 99):
            result[direction + "/p%d" % percentile] = float(
                np.percentile(values, percentile)
            )
        for threshold in DEFAULT_DISTANCE_HIT_THRESHOLDS:
            label = ("%g" % float(threshold)).replace(".", "p")
            tolerance = max(1e-8, float(threshold) * 1e-6)
            result[direction + "/hit_" + label] = float(
                np.mean(values <= float(threshold) + tolerance)
            )
    return result


def deterministic_assignment_distance(
    prediction: np.ndarray,
    reference: np.ndarray,
    max_range: float,
    points: int,
    seed: int,
) -> float:
    prediction = filter_range(prediction, max_range)
    reference = filter_range(reference, max_range)
    count = min(int(points), len(prediction), len(reference))
    if count <= 0:
        return float("nan")
    pred_rng = np.random.default_rng(seed)
    ref_rng = np.random.default_rng(seed + 1000003)
    pred = prediction[pred_rng.choice(len(prediction), count, replace=False)]
    ref = reference[ref_rng.choice(len(reference), count, replace=False)]
    cost = cdist(pred, ref, metric="euclidean")
    rows, columns = linear_sum_assignment(cost)
    return float(cost[rows, columns].mean())


def _deterministic_point_sample(points: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Sample at most ``count`` points without changing smaller point sets."""
    value = np.asarray(points, dtype=np.float64)
    if len(value) <= int(count):
        return value
    rng = np.random.default_rng(int(seed))
    return value[rng.choice(len(value), int(count), replace=False)]


def fan_approxmatch_cost(prediction: np.ndarray, reference: np.ndarray) -> float:
    """Fan et al. (2017) ApproxMatch cost, normalized by transport mass.

    This is a NumPy implementation of the transport schedule used by the
    canonical ``approxmatch`` CUDA op. Unlike a one-to-one Hungarian match,
    it supports unequal cardinalities by assigning total mass ``max(N, M)``.
    Pair costs are Euclidean distances, matching the original MatchCost op.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if prediction.ndim != 2 or reference.ndim != 2:
        raise ValueError("ApproxMatch inputs must be two-dimensional point arrays")
    if prediction.shape[1] != reference.shape[1]:
        raise ValueError("ApproxMatch point dimensions must agree")
    if len(prediction) == 0 or len(reference) == 0:
        return float("nan")

    squared_distance = cdist(prediction, reference, metric="sqeuclidean")
    distance = np.sqrt(np.maximum(squared_distance, 0.0))
    pred_count = len(prediction)
    ref_count = len(reference)
    pred_mass = 1.0 if pred_count >= ref_count else ref_count / pred_count
    ref_mass = pred_count / ref_count if pred_count >= ref_count else 1.0
    remaining_pred = np.full(pred_count, pred_mass, dtype=np.float64)
    remaining_ref = np.full(ref_count, ref_mass, dtype=np.float64)
    total_cost = 0.0

    # Same ten-level annealing schedule as Fan et al.'s approxmatch kernel.
    for level_index in range(7, -3, -1):
        level = 0.0 if level_index == -2 else -(4.0**level_index)
        match = np.exp(level * squared_distance) * remaining_ref[None, :]
        row_sum = match.sum(axis=1)
        match *= (remaining_pred / np.maximum(row_sum, 1.0e-9))[:, None]
        column_sum = match.sum(axis=0)
        match *= np.minimum(
            remaining_ref / np.maximum(column_sum, 1.0e-9), 1.0
        )[None, :]
        remaining_pred = np.maximum(remaining_pred - match.sum(axis=1), 0.0)
        remaining_ref = np.maximum(remaining_ref - match.sum(axis=0), 0.0)
        total_cost += float(np.sum(match * distance))

    return total_cost / float(max(pred_count, ref_count))


def paper_emd_distance(
    prediction: np.ndarray,
    reference: np.ndarray,
    max_range: float,
    points: int,
    seed: int,
) -> float:
    """Paper-calibrated EMD protocol used for ScoreLiDAR comparisons.

    Clouds are range-filtered, independently and deterministically sampled to
    at most ``points`` points, then compared with Fan ApproxMatch. A 64-point
    budget reproduces the paper's LiDiff reference EMD (22.15) on our fixed
    20-frame benchmark to table precision.
    """
    if int(points) <= 0:
        raise ValueError("points must be positive")
    prediction = filter_range(prediction, max_range)
    reference = filter_range(reference, max_range)
    if prediction.size == 0 or reference.size == 0:
        return float("nan")
    pred = _deterministic_point_sample(prediction, int(points), int(seed))
    ref = _deterministic_point_sample(reference, int(points), int(seed) + 1000003)
    return fan_approxmatch_cost(pred, ref)


def occupied_voxel_ids(points: np.ndarray, max_range: float, voxel_size: float) -> np.ndarray:
    """Return sparse voxel ids matching LiDiff's [-range, range]^3 histogram grid."""
    value = filter_range(points, max_range)
    bins = int(2.0 * float(max_range) / float(voxel_size))
    if bins <= 0:
        raise ValueError("voxel_size must be positive and no larger than twice max_range")
    if value.size == 0:
        return np.empty(0, dtype=np.int64)

    coordinates = np.floor((value + float(max_range)) / float(voxel_size)).astype(np.int64)
    inside = np.all((coordinates >= 0) & (coordinates < bins), axis=1)
    coordinates = coordinates[inside]
    linear = (
        coordinates[:, 0] * bins * bins
        + coordinates[:, 1] * bins
        + coordinates[:, 2]
    )
    return np.unique(linear)


def voxel_occupancy_counts(
    prediction: np.ndarray,
    reference: np.ndarray,
    max_range: float,
    voxel_sizes: Sequence[float] = DEFAULT_IOU_VOXEL_SIZES,
) -> Dict[float, Tuple[int, int]]:
    """Return intersection and union counts for LiDiff-compatible occupancy IoU."""
    result = {}
    for voxel_size in voxel_sizes:
        size = float(voxel_size)
        pred_ids = occupied_voxel_ids(prediction, max_range, size)
        ref_ids = occupied_voxel_ids(reference, max_range, size)
        intersection = int(np.intersect1d(pred_ids, ref_ids, assume_unique=True).size)
        union = int(pred_ids.size + ref_ids.size - intersection)
        result[size] = (intersection, union)
    return result


def voxel_occupancy_stats(
    prediction: np.ndarray,
    reference: np.ndarray,
    max_range: float,
    voxel_sizes: Sequence[float] = DEFAULT_IOU_VOXEL_SIZES,
) -> Dict[float, Tuple[int, int, int, int]]:
    """Return intersection, union, prediction occupancy, and reference occupancy."""
    result = {}
    for voxel_size in voxel_sizes:
        size = float(voxel_size)
        pred_ids = occupied_voxel_ids(prediction, max_range, size)
        ref_ids = occupied_voxel_ids(reference, max_range, size)
        intersection = int(np.intersect1d(pred_ids, ref_ids, assume_unique=True).size)
        union = int(pred_ids.size + ref_ids.size - intersection)
        result[size] = (intersection, union, int(pred_ids.size), int(ref_ids.size))
    return result


def voxel_distribution_statistics(
    prediction: np.ndarray,
    reference: np.ndarray,
    max_range: float,
    voxel_size: float,
) -> Dict[str, float]:
    prediction_filtered = filter_range(prediction, max_range)
    reference_filtered = filter_range(reference, max_range)
    pred_ids = occupied_voxel_ids(prediction_filtered, max_range, voxel_size)
    ref_ids = occupied_voxel_ids(reference_filtered, max_range, voxel_size)
    return {
        "occupied_count_ratio": float(pred_ids.size / max(ref_ids.size, 1)),
        "collision_ratio": float(1.0 - pred_ids.size / max(len(prediction_filtered), 1)),
        "reference_collision_ratio": float(1.0 - ref_ids.size / max(len(reference_filtered), 1)),
    }


def geometry_statistics(
    prediction: np.ndarray,
    geometry: Dict[str, np.ndarray],
    workers: int = 1,
) -> Dict[str, float]:
    keypoints = np.asarray(geometry["keypoints"], dtype=np.float32)
    distances, indices = cKDTree(np.asarray(prediction, dtype=np.float32)).query(
        keypoints, k=1, workers=int(workers)
    )
    representatives = np.asarray(prediction, dtype=np.float32)[indices]
    result = {
        "keypoint_recall_0p1m": float(np.mean(distances <= 0.1)),
        "keypoint_recall_0p2m": float(np.mean(distances <= 0.2)),
        "keypoint_distance_p50": float(np.percentile(distances, 50)),
        "keypoint_distance_p90": float(np.percentile(distances, 90)),
        "keypoint_duplicate_rate": float(1.0 - np.unique(indices).size / max(indices.size, 1)),
    }
    scales = np.asarray(geometry["keypoint_scale"])
    for scale, label in ((0, "fine"), (1, "coarse")):
        mask = scales == scale
        if np.any(mask):
            result["keypoint_%s_recall_0p1m" % label] = float(np.mean(distances[mask] <= 0.1))
            result["keypoint_%s_recall_0p2m" % label] = float(np.mean(distances[mask] <= 0.2))
    edge_index = np.asarray(geometry["edge_index"], dtype=np.int64)
    edge_valid = np.asarray(geometry["edge_valid"], dtype=np.bool_)
    edge_target = np.asarray(geometry["edge_length"], dtype=np.float32)
    predicted_length = np.linalg.norm(
        representatives[edge_index[:, 0]] - representatives[edge_index[:, 1]], axis=1
    )
    edge_error = np.abs(predicted_length - edge_target) / np.maximum(edge_target, 0.05)
    if np.any(edge_valid):
        result["edge_relative_error_p50"] = float(np.percentile(edge_error[edge_valid], 50))
        result["edge_relative_error_p90"] = float(np.percentile(edge_error[edge_valid], 90))
    angle_index = np.asarray(geometry["angle_index"], dtype=np.int64)
    angle_valid = np.asarray(geometry["angle_valid"], dtype=np.bool_)
    angle_target = np.asarray(geometry["angle_cosine"], dtype=np.float32)
    first = representatives[angle_index[:, 1]] - representatives[angle_index[:, 0]]
    second = representatives[angle_index[:, 2]] - representatives[angle_index[:, 0]]
    cosine = np.sum(first * second, axis=1) / np.maximum(
        np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1), 1e-6
    )
    angle_error = np.degrees(
        np.abs(np.arccos(np.clip(cosine, -1, 1)) - np.arccos(np.clip(angle_target, -1, 1)))
    )
    if np.any(angle_valid):
        result["angle_error_deg_p50"] = float(np.percentile(angle_error[angle_valid], 50))
        result["angle_error_deg_p90"] = float(np.percentile(angle_error[angle_valid], 90))
    return result


def voxel_size_label(voxel_size: float) -> str:
    return ("%g" % float(voxel_size)).replace(".", "p") + "m"


def cloud_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    max_range: float,
    workers: int = 1,
    emd_points: int = 0,
    include_jsd: bool = False,
    seed: int = 0,
) -> Dict[str, float]:
    result = {"chamfer": chamfer_distance(prediction, reference, max_range, workers)}
    if include_jsd:
        from trajsculpt.compat import ensure_lidiff_on_path

        ensure_lidiff_on_path()
        import open3d as o3d
        from lidiff.utils.histogram_metrics import compute_hist_metrics

        pred_filtered = filter_range(prediction, max_range)
        ref_filtered = filter_range(reference, max_range)
        pred_cloud = o3d.geometry.PointCloud()
        ref_cloud = o3d.geometry.PointCloud()
        pred_cloud.points = o3d.utility.Vector3dVector(pred_filtered.astype(np.float64))
        ref_cloud.points = o3d.utility.Vector3dVector(ref_filtered.astype(np.float64))
        result["jsd_bev"] = float(compute_hist_metrics(ref_cloud, pred_cloud, bev=True))
    if emd_points > 0:
        result["emd"] = paper_emd_distance(
            prediction, reference, max_range, emd_points, seed
        )
    return result
