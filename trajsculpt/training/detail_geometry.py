from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


VOXEL_OFFSETS = torch.tensor(
    [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)],
    dtype=torch.long,
)


@dataclass
class DetailGeometryBreakdown:
    voxel_dice: torch.Tensor
    occupied_count: torch.Tensor
    density_collision: torch.Tensor
    sliced_ot: torch.Tensor
    keypoint_coverage: torch.Tensor
    remote_coverage: torch.Tensor
    edge_length: torch.Tensor
    corner_angle: torch.Tensor
    diagnostics: Dict[str, torch.Tensor]

    def components(self) -> Dict[str, torch.Tensor]:
        return {
            "voxel_dice": self.voxel_dice,
            "occupied_count": self.occupied_count,
            "density_collision": self.density_collision,
            "sliced_ot": self.sliced_ot,
            "keypoint_coverage": self.keypoint_coverage,
            "remote_coverage": self.remote_coverage,
            "edge_length": self.edge_length,
            "corner_angle": self.corner_angle,
        }


def _inside(points: torch.Tensor, max_range: float) -> torch.Tensor:
    return torch.linalg.vector_norm(points, dim=-1) < float(max_range)


def _linear_ids(coordinates: torch.Tensor, bins: int) -> torch.Tensor:
    return coordinates[:, 0] * bins * bins + coordinates[:, 1] * bins + coordinates[:, 2]


def _trilinear_entries(
    points: torch.Tensor,
    voxel_size: float,
    max_range: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """LiDiff-grid sparse trilinear entries; integer cells stay off graph."""
    points = points[_inside(points, max_range)]
    bins = int(2.0 * float(max_range) / float(voxel_size))
    if bins <= 0:
        raise ValueError("voxel_size must be positive and fit inside the LiDiff range")
    if points.numel() == 0:
        return (
            torch.empty(0, dtype=torch.long, device=points.device),
            points.new_empty((0,)),
        )
    grid = (points + float(max_range)) / float(voxel_size)
    base = torch.floor(grid).detach().long()
    fraction = grid - base.to(grid.dtype)
    offsets = VOXEL_OFFSETS.to(points.device)
    coordinates = base[:, None, :] + offsets[None, :, :]
    factors = torch.where(offsets[None, :, :] == 1, fraction[:, None, :], 1.0 - fraction[:, None, :])
    weights = factors.prod(dim=-1)
    valid = ((coordinates >= 0) & (coordinates < bins)).all(dim=-1)
    return _linear_ids(coordinates[valid], bins), weights[valid]


def _aligned_sparse_masses(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    voxel_size: float,
    max_range: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    pred_ids, pred_weights = _trilinear_entries(prediction, voxel_size, max_range)
    ref_ids, ref_weights = _trilinear_entries(reference.detach(), voxel_size, max_range)
    if pred_ids.numel() + ref_ids.numel() == 0:
        zero = prediction.new_zeros((1,))
        return zero, zero
    all_ids = torch.cat((pred_ids, ref_ids))
    _, inverse = torch.unique(all_ids, sorted=True, return_inverse=True)
    count = int(inverse.max().item()) + 1
    pred_mass = prediction.new_zeros((count,))
    ref_mass = prediction.new_zeros((count,))
    pred_mass.scatter_add_(0, inverse[: pred_ids.numel()], pred_weights)
    ref_mass.scatter_add_(0, inverse[pred_ids.numel() :], ref_weights.to(prediction.dtype))
    return pred_mass, ref_mass


def sparse_occupancy_losses(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    voxel_sizes: Sequence[float],
    scale_weights: Sequence[float],
    max_range: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    if len(voxel_sizes) != len(scale_weights) or not voxel_sizes:
        raise ValueError("voxel sizes and scale weights must be non-empty and equal length")
    zero = prediction.sum() * 0.0
    dice_total = zero
    count_total = zero
    density_total = zero
    diagnostics: Dict[str, torch.Tensor] = {}
    weight_sum = max(float(sum(scale_weights)), 1e-12)
    for voxel_size, scale_weight in zip(voxel_sizes, scale_weights):
        per_dice = zero
        per_count = zero
        per_density = zero
        ratios = []
        collisions = []
        for batch_index in range(prediction.shape[0]):
            pred_mass, ref_mass = _aligned_sparse_masses(
                prediction[batch_index], reference[batch_index], float(voxel_size), max_range
            )
            # Saturating soft occupancy prevents duplicates from linearly increasing overlap.
            pred_probability = -torch.expm1(-pred_mass)
            ref_probability = -torch.expm1(-ref_mass)
            numerator = 2.0 * torch.dot(pred_probability, ref_probability)
            denominator = pred_probability.square().sum() + ref_probability.square().sum()
            per_dice = per_dice + 1.0 - (numerator + 1e-6) / (denominator + 1e-6)
            pred_count = pred_probability.sum()
            ref_count = ref_probability.sum().detach()
            ratio = (pred_count + 1e-6) / (ref_count + 1e-6)
            per_count = per_count + F.smooth_l1_loss(torch.log(ratio), torch.zeros_like(ratio))

            # Match density only where either cloud contributes mass. It is zero for identical
            # clouds and penalizes many-to-one mass even after occupancy has saturated.
            pred_norm = pred_mass / pred_mass[pred_mass > 0].mean().clamp_min(1e-6)
            ref_norm = ref_mass / ref_mass[ref_mass > 0].mean().clamp_min(1e-6)
            per_density = per_density + F.smooth_l1_loss(
                torch.log1p(pred_norm), torch.log1p(ref_norm.detach())
            )
            ratios.append(ratio.detach())
            collisions.append(
                (torch.relu(pred_norm - ref_norm.detach()).sum() / pred_norm.sum().clamp_min(1e-6)).detach()
            )
        batch_scale = 1.0 / float(prediction.shape[0])
        per_dice = per_dice * batch_scale
        per_count = per_count * batch_scale
        per_density = per_density * batch_scale
        normalized_weight = float(scale_weight) / weight_sum
        dice_total = dice_total + normalized_weight * per_dice
        count_total = count_total + normalized_weight * per_count
        density_total = density_total + normalized_weight * per_density
        label = ("%g" % float(voxel_size)).replace(".", "p") + "m"
        diagnostics["voxel_dice_" + label] = per_dice.detach()
        diagnostics["occupied_count_ratio_" + label] = torch.stack(ratios).mean()
        diagnostics["collision_ratio_" + label] = torch.stack(collisions).mean()
    return dice_total, count_total, density_total, diagnostics


def sparse_support_calibration_loss(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    voxel_sizes: Sequence[float],
    scale_weights: Sequence[float],
    max_range: float,
    focal_gamma: float = 2.0,
    density_margin: float = 0.09531,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Balanced FP/FN and over/under-density loss on sparse trilinear support.

    FP and FN are normalized separately, so thin/rare structures cannot be
    drowned by the large road/background support. Density terms use log mass
    and only compare voxels occupied by the detached reference.
    """
    if len(voxel_sizes) != len(scale_weights) or not voxel_sizes:
        raise ValueError("voxel sizes and scale weights must be non-empty and equal length")
    zero = prediction.sum() * 0.0
    total = zero
    diagnostics: Dict[str, torch.Tensor] = {}
    weight_sum = max(float(sum(scale_weights)), 1e-12)
    components = {name: zero for name in ("fp", "fn", "over", "under")}
    for voxel_size, scale_weight in zip(voxel_sizes, scale_weights):
        fp_total = fn_total = over_total = under_total = zero
        fp_rates = []
        fn_rates = []
        over_rates = []
        under_rates = []
        for batch_index in range(prediction.shape[0]):
            pred_mass, ref_mass = _aligned_sparse_masses(
                prediction[batch_index], reference[batch_index], float(voxel_size), max_range
            )
            pred_prob = -torch.expm1(-pred_mass)
            ref_prob = -torch.expm1(-ref_mass).detach()
            fp_weight = pred_prob * (1.0 - ref_prob).pow(float(focal_gamma))
            fn_weight = ref_prob * (1.0 - pred_prob).pow(float(focal_gamma))
            fp_total = fp_total + fp_weight.sum() / pred_prob.sum().clamp_min(1e-6)
            fn_total = fn_total + fn_weight.sum() / ref_prob.sum().clamp_min(1e-6)
            ref_mask = ref_prob > 0.05
            if bool(ref_mask.any()):
                log_pred = torch.log1p(pred_mass[ref_mask])
                log_ref = torch.log1p(ref_mass[ref_mask].detach())
                over = F.softplus(log_pred - log_ref - float(density_margin))
                under = F.softplus(log_ref - log_pred - float(density_margin))
                over_total = over_total + over.mean()
                under_total = under_total + under.mean()
                over_rates.append((log_pred > log_ref + float(density_margin)).float().mean())
                under_rates.append((log_ref > log_pred + float(density_margin)).float().mean())
            else:
                over_rates.append(zero.detach())
                under_rates.append(zero.detach())
            fp_rates.append((pred_prob > 0.05).float().mean().detach())
            fn_rates.append((ref_prob > 0.05).float().mean().detach())
        batch_scale = 1.0 / float(prediction.shape[0])
        normalized = float(scale_weight) / weight_sum
        fp = fp_total * batch_scale
        fn = fn_total * batch_scale
        over = over_total * batch_scale
        under = under_total * batch_scale
        components["fp"] = components["fp"] + normalized * fp
        components["fn"] = components["fn"] + normalized * fn
        components["over"] = components["over"] + normalized * over
        components["under"] = components["under"] + normalized * under
        label = ("%g" % float(voxel_size)).replace(".", "p") + "m"
        diagnostics["support_fp_" + label] = torch.stack(fp_rates).mean()
        diagnostics["support_fn_" + label] = torch.stack(fn_rates).mean()
        diagnostics["support_over_" + label] = torch.stack(over_rates).mean()
        diagnostics["support_under_" + label] = torch.stack(under_rates).mean()
    total = (
        0.35 * components["fp"]
        + 0.35 * components["fn"]
        + 0.15 * components["over"]
        + 0.15 * components["under"]
    )
    diagnostics.update({"support_" + name: value.detach() for name, value in components.items()})
    return total, diagnostics


def _hard_voxel_centroids(
    points: torch.Tensor,
    voxel_size: float,
    max_range: float,
) -> torch.Tensor:
    points = points[_inside(points, max_range)]
    if points.numel() == 0:
        return points.reshape(0, 3)
    bins = int(2.0 * float(max_range) / float(voxel_size))
    coordinates = torch.floor((points + float(max_range)) / float(voxel_size)).detach().long()
    valid = ((coordinates >= 0) & (coordinates < bins)).all(dim=-1)
    points = points[valid]
    ids = _linear_ids(coordinates[valid], bins)
    _, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    count = int(inverse.max().item()) + 1
    centroids = points.new_zeros((count, 3))
    centroids.scatter_add_(0, inverse[:, None].expand(-1, 3), points)
    populations = points.new_zeros((count,))
    populations.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=points.dtype))
    return centroids / populations[:, None].clamp_min(1.0)


def deterministic_representatives(points: torch.Tensor, count: int) -> torch.Tensor:
    if points.shape[0] == 0:
        return points.new_zeros((count, 3))
    indices = torch.linspace(0, points.shape[0] - 1, count, device=points.device).round().long()
    return points[indices]


def fixed_projection_directions(count: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Fibonacci sphere: deterministic, well spread, and independent of process RNG state.
    index = torch.arange(count, device=device, dtype=dtype) + 0.5
    z = 1.0 - 2.0 * index / float(count)
    radius = torch.sqrt((1.0 - z.square()).clamp_min(0.0))
    angle = index * (np.pi * (3.0 - np.sqrt(5.0)))
    return torch.stack((radius * torch.cos(angle), radius * torch.sin(angle), z), dim=-1)


def voxel_stratified_sliced_ot(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    voxel_size: float,
    max_range: float,
    representative_points: int = 1024,
    projection_directions: int = 32,
) -> torch.Tensor:
    total = prediction.sum() * 0.0
    directions = fixed_projection_directions(
        projection_directions, prediction.device, prediction.dtype
    )
    for batch_index in range(prediction.shape[0]):
        pred = deterministic_representatives(
            _hard_voxel_centroids(prediction[batch_index], voxel_size, max_range),
            representative_points,
        )
        ref = deterministic_representatives(
            _hard_voxel_centroids(reference[batch_index].detach(), voxel_size, max_range),
            representative_points,
        )
        pred_projection = torch.sort(pred @ directions.T, dim=0).values
        ref_projection = torch.sort(ref @ directions.T, dim=0).values
        total = total + torch.abs(pred_projection - ref_projection).mean()
    return total / float(prediction.shape[0])


def _nearest_prediction_indices(keypoints: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    indices = []
    for batch_index in range(prediction.shape[0]):
        pred_np = prediction[batch_index].detach().cpu().numpy().astype(np.float32)
        key_np = keypoints[batch_index].detach().cpu().numpy().astype(np.float32)
        _, selected = cKDTree(pred_np).query(key_np, k=1)
        indices.append(torch.as_tensor(selected, dtype=torch.long, device=prediction.device))
    return torch.stack(indices)


def uncovered_unique_keypoint_loss(
    prediction: torch.Tensor,
    keypoints: torch.Tensor,
    saliency: torch.Tensor,
    scales: torch.Tensor,
    threshold: float,
    candidate_k: int,
    reserved_prediction_out: Optional[Sequence[set[int]]] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Assign uncovered structural keypoints to distinct nearby prediction points."""
    zero = prediction.sum() * 0.0
    total = zero
    covered_counts = []
    active_counts = []
    assigned_counts = []
    skipped_counts = []
    exhaustion_rates = []
    scale_counts = {0: [], 1: []}
    for batch_index in range(prediction.shape[0]):
        pred_np = prediction[batch_index].detach().cpu().numpy().astype(np.float32)
        key_np = keypoints[batch_index].detach().cpu().numpy().astype(np.float32)
        local_k = min(int(candidate_k), len(pred_np))
        distances, candidates = cKDTree(pred_np).query(key_np, k=local_k, workers=1)
        distances = np.asarray(distances)
        candidates = np.asarray(candidates)
        if local_k == 1:
            distances = distances[:, None]
            candidates = candidates[:, None]
        nearest = distances[:, 0]
        covered = nearest <= float(threshold)
        reserved = {int(index) for index in candidates[covered, 0]}
        active = np.flatnonzero(~covered)
        saliency_np = saliency[batch_index].detach().cpu().numpy()
        order = active[np.lexsort((active, -saliency_np[active], -nearest[active]))]
        used = set(reserved)
        if reserved_prediction_out is not None:
            reserved_prediction_out[batch_index].update(used)
        assigned_keypoints = []
        assigned_predictions = []
        for keypoint_index in order:
            selected = next(
                (int(index) for index in candidates[keypoint_index] if int(index) not in used),
                None,
            )
            if selected is None:
                continue
            used.add(selected)
            assigned_keypoints.append(int(keypoint_index))
            assigned_predictions.append(selected)
        if reserved_prediction_out is not None:
            reserved_prediction_out[batch_index].update(assigned_predictions)

        covered_counts.append(float(covered.sum()))
        active_counts.append(float(len(active)))
        assigned_counts.append(float(len(assigned_keypoints)))
        skipped = len(active) - len(assigned_keypoints)
        skipped_counts.append(float(skipped))
        exhaustion_rates.append(float(skipped) / max(float(len(active)), 1.0))
        if assigned_keypoints:
            keypoint_indices = torch.as_tensor(
                assigned_keypoints, dtype=torch.long, device=prediction.device
            )
            prediction_indices = torch.as_tensor(
                assigned_predictions, dtype=torch.long, device=prediction.device
            )
            pair_loss = F.smooth_l1_loss(
                prediction[batch_index, prediction_indices],
                keypoints[batch_index, keypoint_indices].detach(),
                reduction="none",
            ).mean(dim=-1)
            per_scale = []
            for scale in (0, 1):
                mask = scales[batch_index, keypoint_indices] == scale
                scale_counts[scale].append(float(mask.sum()))
                if bool(mask.any()):
                    weights = saliency[batch_index, keypoint_indices][mask].detach().clamp_min(1e-3)
                    per_scale.append((pair_loss[mask] * weights).sum() / weights.sum())
            if per_scale:
                total = total + torch.stack(per_scale).mean()
        else:
            scale_counts[0].append(0.0)
            scale_counts[1].append(0.0)

    divisor = float(prediction.shape[0])
    diagnostics = {
        "keypoint_unique_covered_count": prediction.new_tensor(covered_counts).mean(),
        "keypoint_unique_active_count": prediction.new_tensor(active_counts).mean(),
        "keypoint_unique_assigned_count": prediction.new_tensor(assigned_counts).mean(),
        "keypoint_unique_skipped_count": prediction.new_tensor(skipped_counts).mean(),
        "keypoint_unique_assignment_ratio": (
            prediction.new_tensor(assigned_counts).sum()
            / prediction.new_tensor(active_counts).sum().clamp_min(1.0)
        ),
        "keypoint_unique_candidate_exhaustion_ratio": prediction.new_tensor(exhaustion_rates).mean(),
        "keypoint_unique_scale0_count": prediction.new_tensor(scale_counts[0]).mean(),
        "keypoint_unique_scale1_count": prediction.new_tensor(scale_counts[1]).mean(),
    }
    return total / divisor, diagnostics


def remote_unique_coverage_loss(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    reserved_prediction: Optional[Sequence[set[int]]] = None,
    threshold: float = 0.5,
    max_distance: float = 2.0,
    voxel_size: float = 0.2,
    max_points: int = 512,
    candidate_k: int = 16,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Cover sparse far GT representatives with distinct prediction points."""
    zero = prediction.sum() * 0.0
    total = zero
    active_counts, assigned_counts, skipped_counts, exhaustion = [], [], [], []
    source_p90, source_mean = [], []
    for batch_index in range(prediction.shape[0]):
        pred_np = prediction[batch_index].detach().cpu().numpy().astype(np.float32)
        ref_np = reference[batch_index].detach().cpu().numpy().astype(np.float32)
        tree = cKDTree(pred_np)
        distances, nearest = tree.query(ref_np, k=1, workers=1)
        distances = np.asarray(distances)
        nearest = np.asarray(nearest)
        candidates = np.flatnonzero((distances > threshold) & (distances <= max_distance))
        if candidates.size:
            voxel_ids = np.floor(ref_np[candidates] / float(voxel_size)).astype(np.int64)
            chosen = {}
            for local, voxel in zip(candidates.tolist(), voxel_ids.tolist()):
                key = tuple(voxel)
                if key not in chosen or distances[local] > distances[chosen[key]] or (distances[local] == distances[chosen[key]] and local < chosen[key]):
                    chosen[key] = local
            candidates = np.asarray(list(chosen.values()), dtype=np.int64)
            order = np.lexsort((candidates, -distances[candidates]))
            candidates = candidates[order[: int(max_points)]]
        active_counts.append(float(len(candidates)))
        source_mean.append(float(distances[candidates].mean()) if len(candidates) else 0.0)
        source_p90.append(float(np.quantile(distances[candidates], 0.9)) if len(candidates) else 0.0)
        used = set() if reserved_prediction is None else set(reserved_prediction[batch_index])
        local_k = min(int(candidate_k), len(pred_np))
        if len(candidates) and local_k:
            _, candidate_indices = tree.query(ref_np[candidates], k=local_k, workers=1)
            candidate_indices = np.asarray(candidate_indices)
            if local_k == 1:
                candidate_indices = candidate_indices[:, None]
            assigned_ref, assigned_pred = [], []
            for row, ref_index in enumerate(candidates.tolist()):
                selected = next((int(index) for index in candidate_indices[row] if int(index) not in used), None)
                if selected is not None:
                    used.add(selected); assigned_ref.append(ref_index); assigned_pred.append(selected)
            if assigned_ref:
                ri = torch.as_tensor(assigned_ref, dtype=torch.long, device=prediction.device)
                pi = torch.as_tensor(assigned_pred, dtype=torch.long, device=prediction.device)
                total = total + F.smooth_l1_loss(prediction[batch_index, pi], reference[batch_index, ri].detach())
            assigned_counts.append(float(len(assigned_ref)))
        else:
            assigned_counts.append(0.0)
        skipped = len(candidates) - int(assigned_counts[-1])
        skipped_counts.append(float(skipped)); exhaustion.append(float(skipped) / max(float(len(candidates)), 1.0))
    diagnostics = {
        "remote_active_count": prediction.new_tensor(active_counts).mean(),
        "remote_assigned_count": prediction.new_tensor(assigned_counts).mean(),
        "remote_skipped_count": prediction.new_tensor(skipped_counts).mean(),
        "remote_assignment_ratio": prediction.new_tensor(assigned_counts).sum() / prediction.new_tensor(active_counts).sum().clamp_min(1.0),
        "remote_candidate_exhaustion_ratio": prediction.new_tensor(exhaustion).mean(),
        "remote_source_distance_mean": prediction.new_tensor(source_mean).mean(),
        "remote_source_distance_p90": prediction.new_tensor(source_p90).mean(),
    }
    return total / float(prediction.shape[0]), diagnostics


def geometry_constraint_losses(
    prediction: torch.Tensor,
    geometry: Optional[Dict[str, torch.Tensor]],
    reference: Optional[torch.Tensor] = None,
    remote_coverage_weight: float = 0.0,
    remote_coverage_threshold: float = 0.5,
    remote_coverage_max_distance: float = 2.0,
    remote_coverage_voxel_size: float = 0.2,
    remote_coverage_points: int = 512,
    keypoint_mode: str = "nearest",
    keypoint_threshold: float = 0.2,
    keypoint_candidate_k: int = 16,
    remote_coverage_out: Optional[list[torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    zero = prediction.sum() * 0.0
    if geometry is None:
        if remote_coverage_out is not None:
            remote_coverage_out.append(zero)
        return zero, zero, zero, {}
    reserved_prediction = [set() for _ in range(prediction.shape[0])]
    keypoints = geometry["keypoints"].to(prediction.device, prediction.dtype)
    saliency = geometry["saliency"].to(prediction.device, prediction.dtype)
    nearest_indices = _nearest_prediction_indices(keypoints, prediction)
    representatives = torch.gather(
        prediction, 1, nearest_indices[..., None].expand(-1, -1, 3)
    )
    distances = torch.linalg.vector_norm(representatives - keypoints, dim=-1)
    if keypoint_mode == "uncovered_unique":
        keypoint_loss, unique_diagnostics = uncovered_unique_keypoint_loss(
            prediction,
            keypoints,
            saliency,
            geometry["keypoint_scale"].to(prediction.device).long(),
            keypoint_threshold,
            keypoint_candidate_k,
            reserved_prediction_out=reserved_prediction,
        )
    else:
        normalized_saliency = saliency / saliency.sum(dim=1, keepdim=True).clamp_min(1e-6)
        keypoint_loss = (
            normalized_saliency * F.smooth_l1_loss(representatives, keypoints, reduction="none").mean(-1)
        ).sum(dim=1).mean()
        unique_diagnostics = {}
        for batch_index, indices in enumerate(nearest_indices):
            reserved_prediction[batch_index].update(int(index) for index in indices.tolist())

    edge_index = geometry["edge_index"].to(prediction.device).long()
    edge_valid = geometry["edge_valid"].to(prediction.device).bool()
    edge_target = geometry["edge_length"].to(prediction.device, prediction.dtype)
    batch_ids = torch.arange(prediction.shape[0], device=prediction.device)[:, None]
    edge_start = representatives[batch_ids, edge_index[..., 0]]
    edge_end = representatives[batch_ids, edge_index[..., 1]]
    predicted_length = torch.linalg.vector_norm(edge_end - edge_start, dim=-1)
    edge_error = torch.abs(predicted_length - edge_target) / edge_target.clamp_min(0.05)
    edge_loss = F.smooth_l1_loss(
        predicted_length[edge_valid] / edge_target[edge_valid].clamp_min(0.05),
        torch.ones_like(predicted_length[edge_valid]),
    ) if bool(edge_valid.any()) else zero

    angle_index = geometry["angle_index"].to(prediction.device).long()
    angle_valid = geometry["angle_valid"].to(prediction.device).bool()
    angle_target = geometry["angle_cosine"].to(prediction.device, prediction.dtype)
    center = representatives[batch_ids, angle_index[..., 0]]
    first = representatives[batch_ids, angle_index[..., 1]] - center
    second = representatives[batch_ids, angle_index[..., 2]] - center
    predicted_cosine = F.cosine_similarity(first, second, dim=-1, eps=1e-6)
    angle_loss = F.smooth_l1_loss(
        predicted_cosine[angle_valid], angle_target[angle_valid]
    ) if bool(angle_valid.any()) else zero
    duplicate_rate = 1.0 - torch.tensor(
        [torch.unique(row).numel() / float(row.numel()) for row in nearest_indices],
        device=prediction.device,
        dtype=prediction.dtype,
    ).mean()
    diagnostics = {
        "keypoint_distance_p50": torch.quantile(distances.detach(), 0.5),
        "keypoint_distance_p90": torch.quantile(distances.detach(), 0.9),
        "keypoint_recall_0p1m": (distances.detach() <= 0.1).float().mean(),
        "keypoint_recall_0p2m": (distances.detach() <= 0.2).float().mean(),
        "keypoint_duplicate_rate": duplicate_rate.detach(),
        "edge_relative_error_p50": torch.quantile(edge_error[edge_valid].detach(), 0.5) if bool(edge_valid.any()) else zero.detach(),
        "edge_relative_error_p90": torch.quantile(edge_error[edge_valid].detach(), 0.9) if bool(edge_valid.any()) else zero.detach(),
        "angle_error_deg_p50": torch.quantile(
            torch.rad2deg(torch.abs(torch.acos(predicted_cosine[angle_valid].clamp(-1, 1)) - torch.acos(angle_target[angle_valid].clamp(-1, 1)))).detach(), 0.5
        ) if bool(angle_valid.any()) else zero.detach(),
        "angle_error_deg_p90": torch.quantile(
            torch.rad2deg(torch.abs(torch.acos(predicted_cosine[angle_valid].clamp(-1, 1)) - torch.acos(angle_target[angle_valid].clamp(-1, 1)))).detach(), 0.9
        ) if bool(angle_valid.any()) else zero.detach(),
    }
    diagnostics.update(unique_diagnostics)
    remote_loss = zero
    if reference is not None and remote_coverage_weight > 0:
        remote, remote_diagnostics = remote_unique_coverage_loss(
            prediction, reference, reserved_prediction=reserved_prediction,
            threshold=remote_coverage_threshold,
            max_distance=remote_coverage_max_distance, voxel_size=remote_coverage_voxel_size,
            max_points=remote_coverage_points, candidate_k=keypoint_candidate_k,
        )
        remote_loss = remote
        diagnostics.update(remote_diagnostics)
    if remote_coverage_out is not None:
        remote_coverage_out.append(remote_loss)
    return keypoint_loss, edge_loss, angle_loss, diagnostics


def detail_geometry_losses(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    geometry: Optional[Dict[str, torch.Tensor]],
    voxel_sizes: Sequence[float],
    scale_weights: Sequence[float],
    max_range: float,
    ot_voxel_size: float,
    ot_representative_points: int,
    ot_projection_directions: int,
    compute_occupancy: bool,
    compute_ot: bool,
    remote_coverage_weight: float = 0.0,
    remote_coverage_threshold: float = 0.5,
    remote_coverage_max_distance: float = 2.0,
    remote_coverage_voxel_size: float = 0.2,
    remote_coverage_points: int = 512,
    keypoint_mode: str = "nearest",
    keypoint_threshold: float = 0.2,
    keypoint_candidate_k: int = 16,
) -> DetailGeometryBreakdown:
    zero = prediction.sum() * 0.0
    if compute_occupancy:
        dice, count, density, diagnostics = sparse_occupancy_losses(
            prediction, reference, voxel_sizes, scale_weights, max_range
        )
    else:
        dice, count, density, diagnostics = zero, zero, zero, {}
    sliced_ot = voxel_stratified_sliced_ot(
        prediction,
        reference,
        ot_voxel_size,
        max_range,
        ot_representative_points,
        ot_projection_directions,
    ) if compute_ot else zero
    remote_output: list[torch.Tensor] = []
    keypoint, edge, angle, geometry_diagnostics = geometry_constraint_losses(
        prediction,
        geometry,
        reference=reference,
        remote_coverage_weight=remote_coverage_weight,
        remote_coverage_threshold=remote_coverage_threshold,
        remote_coverage_max_distance=remote_coverage_max_distance,
        remote_coverage_voxel_size=remote_coverage_voxel_size,
        remote_coverage_points=remote_coverage_points,
        keypoint_mode=keypoint_mode,
        keypoint_threshold=keypoint_threshold,
        keypoint_candidate_k=keypoint_candidate_k,
        remote_coverage_out=remote_output,
    )
    remote = remote_output[0]
    diagnostics.update(geometry_diagnostics)
    return DetailGeometryBreakdown(
        dice, count, density, sliced_ot, keypoint, remote, edge, angle, diagnostics
    )


def calibrated_weight(reference_gradient: float, raw_gradient: float, target_ratio: float) -> float:
    if reference_gradient <= 0 or raw_gradient <= 0 or target_ratio < 0:
        raise ValueError("gradient calibration requires positive gradients and a non-negative ratio")
    return float(target_ratio) * float(reference_gradient) / float(raw_gradient)
