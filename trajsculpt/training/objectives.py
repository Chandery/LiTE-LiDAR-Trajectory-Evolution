from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from trajsculpt.config import LossConfig
from trajsculpt.training.detail_geometry import detail_geometry_losses, sparse_support_calibration_loss


def nearest_target_tensor(query: torch.Tensor, target: torch.Tensor, workers: int = 1) -> torch.Tensor:
    """Exact full-cloud nearest neighbors with indices computed off graph on CPU."""
    matched = []
    for batch_index in range(query.shape[0]):
        query_np = query[batch_index].detach().cpu().numpy().astype(np.float32)
        target_np = target[batch_index].detach().cpu().numpy().astype(np.float32)
        _, indices = cKDTree(target_np).query(query_np, k=1, workers=int(workers))
        index_tensor = torch.as_tensor(indices, dtype=torch.long, device=target.device)
        matched.append(target[batch_index, index_tensor])
    return torch.stack(matched, dim=0)


def sample_cloud_points(points: torch.Tensor, maximum: int) -> torch.Tensor:
    if maximum <= 0 or points.shape[1] <= maximum:
        return points
    return torch.stack(
        [cloud[torch.randperm(cloud.shape[0], device=cloud.device)[:maximum]] for cloud in points],
        dim=0,
    )


def symmetric_nearest_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    workers: int = 1,
) -> torch.Tensor:
    """Permutation-invariant balanced cloud anchor with gradients to prediction."""
    matched_target = nearest_target_tensor(prediction, target, workers=workers).detach()
    pred_to_target = F.smooth_l1_loss(prediction, matched_target)
    matched_prediction = nearest_target_tensor(target, prediction, workers=workers)
    target_to_pred = F.smooth_l1_loss(matched_prediction, target.detach())
    return 0.5 * (pred_to_target + target_to_pred)




@dataclass
class LossBreakdown:
    total: torch.Tensor
    align: torch.Tensor
    pred_to_teacher: torch.Tensor
    teacher_to_pred: torch.Tensor
    delta_prediction: torch.Tensor
    delta_target: torch.Tensor

    def detached_scalars(self) -> Dict[str, torch.Tensor]:
        return {
            "total": self.total.detach(),
            "align": self.align.detach(),
            "p2t": self.pred_to_teacher.detach(),
            "t2p": self.teacher_to_pred.detach(),
        }


@dataclass
class DirectPathBreakdown:
    total: torch.Tensor
    all_points: torch.Tensor
    motion_balanced: torch.Tensor
    density_balanced: torch.Tensor
    partial_distance_balanced: torch.Tensor
    micro_position: torch.Tensor
    micro_direction: torch.Tensor
    free_space: torch.Tensor
    gt_refinement: torch.Tensor
    prediction: torch.Tensor
    target: torch.Tensor

    def detached_scalars(self) -> Dict[str, torch.Tensor]:
        return {
            "total": self.total.detach(),
            "all": self.all_points.detach(),
            "motion": self.motion_balanced.detach(),
            "density": self.density_balanced.detach(),
            "partial_distance": self.partial_distance_balanced.detach(),
            "micro_position": self.micro_position.detach(),
            "micro_direction": self.micro_direction.detach(),
            "free_space": self.free_space.detach(),
            "gt_refinement": self.gt_refinement.detach(),
        }


def _balanced_quartile_mean(values: torch.Tensor, strata: torch.Tensor) -> torch.Tensor:
    """Mean of four strata, keeping rare high-motion points from disappearing."""
    quantiles = torch.quantile(strata.detach(), values.new_tensor([0.25, 0.5, 0.75]))
    masks = (
        strata <= quantiles[0],
        (strata > quantiles[0]) & (strata <= quantiles[1]),
        (strata > quantiles[1]) & (strata <= quantiles[2]),
        strata > quantiles[2],
    )
    means = [values[mask].mean() for mask in masks if bool(mask.any())]
    return torch.stack(means).mean() if means else values.mean()


def _voxel_density_scores(points: torch.Tensor, voxel_size: float) -> torch.Tensor:
    scores = []
    for cloud in points:
        coordinates = torch.floor(cloud / float(voxel_size)).long()
        _, inverse, counts = torch.unique(
            coordinates, dim=0, return_inverse=True, return_counts=True
        )
        scores.append(counts[inverse].to(cloud.dtype))
    return torch.stack(scores, dim=0)


def _partial_distance_scores(
    source: torch.Tensor,
    partial: torch.Tensor,
    workers: int = 1,
) -> torch.Tensor:
    """Distance-to-partial strata; matching is diagnostic-only and off graph."""
    values = []
    for source_cloud, partial_cloud in zip(source.detach().cpu().numpy(), partial.detach().cpu().numpy()):
        source_cloud = source_cloud.astype(np.float32, copy=False)
        partial_cloud = partial_cloud.astype(np.float32, copy=False)
        if len(partial_cloud) > 50000:
            partial_cloud = partial_cloud[np.linspace(0, len(partial_cloud) - 1, 50000, dtype=np.int64)]
        tree = cKDTree(partial_cloud)
        distances = tree.query(source_cloud, k=1, workers=int(workers))[0]
        values.append(torch.from_numpy(np.asarray(distances, dtype=np.float32)))
    return torch.stack(values, dim=0).to(source.device)


def direct_path_loss(
    source: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    partial: torch.Tensor,
    config: LossConfig,
    micro_position: Optional[torch.Tensor] = None,
    micro_direction: Optional[torch.Tensor] = None,
    free_space: Optional[torch.Tensor] = None,
    gt_refinement: Optional[torch.Tensor] = None,
) -> DirectPathBreakdown:
    """Direct aligned displacement loss with balanced motion/density/visibility strata."""
    prediction_delta = prediction - source
    target_delta = target.detach() - source
    point_error = F.smooth_l1_loss(
        prediction_delta,
        target_delta,
        beta=float(config.path_huber_beta),
        reduction="none",
    ).mean(dim=-1)
    motion = torch.linalg.vector_norm(target_delta.detach(), dim=-1)
    source_density = _voxel_density_scores(source.detach(), config.path_density_voxel_size)
    target_density = _voxel_density_scores(target.detach(), config.path_density_voxel_size)
    density_change = torch.abs(torch.log1p(source_density) - torch.log1p(target_density))
    partial_distance = _partial_distance_scores(
        source, partial, workers=config.nearest_neighbor_workers
    )
    all_points = point_error.mean()
    motion_balanced = torch.stack(
        [_balanced_quartile_mean(point_error[i], motion[i]) for i in range(point_error.shape[0])]
    ).mean()
    density_balanced = torch.stack(
        [_balanced_quartile_mean(point_error[i], density_change[i]) for i in range(point_error.shape[0])]
    ).mean()
    partial_balanced = torch.stack(
        [_balanced_quartile_mean(point_error[i], partial_distance[i]) for i in range(point_error.shape[0])]
    ).mean()
    endpoint_total = (
        float(config.path_all_weight) * all_points
        + float(config.path_motion_weight) * motion_balanced
        + float(config.path_density_weight) * density_balanced
        + float(config.path_partial_distance_weight) * partial_balanced
    ) / max(
        float(config.path_all_weight + config.path_motion_weight + config.path_density_weight + config.path_partial_distance_weight),
        1e-8,
    )
    zero = prediction.new_zeros(())
    micro_position = zero if micro_position is None else micro_position
    micro_direction = zero if micro_direction is None else micro_direction
    free_space = zero if free_space is None else free_space
    gt_refinement = zero if gt_refinement is None else gt_refinement
    total = (
        endpoint_total
        + float(config.path_micro_weight) * micro_position
        + float(config.path_micro_direction_weight) * micro_direction
        + float(config.path_free_space_weight) * free_space
        + gt_refinement
    )
    return DirectPathBreakdown(
        total=total,
        all_points=all_points,
        motion_balanced=motion_balanced,
        density_balanced=density_balanced,
        partial_distance_balanced=partial_balanced,
        micro_position=micro_position,
        micro_direction=micro_direction,
        free_space=free_space,
        gt_refinement=gt_refinement,
        prediction=prediction_delta,
        target=target_delta,
    )


class CTMObjective:
    """Permutation-aware CTM supervision with explicit, independently testable modes."""

    def __init__(self, config: LossConfig):
        self.config = config

    def __call__(
        self,
        source_cloud: torch.Tensor,
        prediction_cloud: torch.Tensor,
        target_cloud: torch.Tensor,
    ) -> LossBreakdown:
        delta_prediction = prediction_cloud - source_cloud
        delta_target = target_cloud - source_cloud
        zero = torch.zeros((), dtype=prediction_cloud.dtype, device=prediction_cloud.device)

        if self.config.target_mode == "aligned_delta":
            align = F.smooth_l1_loss(delta_prediction, delta_target)
            return LossBreakdown(align, align, zero, zero, delta_prediction, delta_target)

        if self.config.target_mode == "nn_cloud":
            matched = nearest_target_tensor(
                prediction_cloud,
                target_cloud,
                workers=self.config.nearest_neighbor_workers,
            ).detach()
            p2t = F.smooth_l1_loss(prediction_cloud, matched)
            return LossBreakdown(p2t, zero, p2t, zero, delta_prediction, matched - source_cloud)

        align = F.smooth_l1_loss(delta_prediction, delta_target)
        matched_target = nearest_target_tensor(
            prediction_cloud,
            target_cloud,
            workers=self.config.nearest_neighbor_workers,
        ).detach()
        p2t = F.smooth_l1_loss(prediction_cloud, matched_target)
        target_subset = sample_cloud_points(target_cloud, self.config.teacher_coverage_points)
        matched_prediction = nearest_target_tensor(
            target_subset,
            prediction_cloud,
            workers=self.config.nearest_neighbor_workers,
        )
        # NN indices are discrete, but the gathered prediction must remain on
        # graph so target-to-prediction contributes a real gradient.
        t2p = F.smooth_l1_loss(matched_prediction, target_subset)
        total = (
            self.config.align_weight * align
            + self.config.pred_to_teacher_weight * p2t
            + self.config.teacher_to_pred_weight * t2p
        )
        return LossBreakdown(total, align, p2t, t2p, delta_prediction, delta_target)


@dataclass
class TeacherFidelityBreakdown:
    total: torch.Tensor
    align: torch.Tensor
    pred_to_teacher: torch.Tensor
    teacher_to_pred: torch.Tensor
    direction: torch.Tensor
    magnitude: torch.Tensor

    def detached_scalars(self) -> Dict[str, torch.Tensor]:
        return {
            "total": self.total.detach(),
            "align": self.align.detach(),
            "p2t": self.pred_to_teacher.detach(),
            "t2p": self.teacher_to_pred.detach(),
            "direction": self.direction.detach(),
            "magnitude": self.magnitude.detach(),
        }


def teacher_fidelity_loss(
    source: torch.Tensor,
    prediction: torch.Tensor,
    teacher: torch.Tensor,
    config: LossConfig,
) -> TeacherFidelityBreakdown:
    """Preserve the cached teacher transition, including aligned particle motion."""
    pred_delta = prediction - source
    teacher_delta = teacher.detach() - source
    align = F.smooth_l1_loss(pred_delta, teacher_delta)
    matched_teacher = nearest_target_tensor(
        prediction, teacher, workers=config.nearest_neighbor_workers
    ).detach()
    pred_to_teacher = F.smooth_l1_loss(prediction, matched_teacher)
    matched_prediction = nearest_target_tensor(
        teacher, prediction, workers=config.nearest_neighbor_workers
    )
    teacher_to_pred = F.smooth_l1_loss(matched_prediction, teacher.detach())

    teacher_norm = torch.linalg.vector_norm(teacher_delta, dim=-1)
    valid = teacher_norm >= float(config.teacher_min_displacement)
    if config.teacher_direction_mode == "motion_weighted":
        direction_valid = teacher_norm > 1e-6
    else:
        direction_valid = valid
    if bool(direction_valid.any()):
        pred_direction = pred_delta[direction_valid]
        teacher_direction = teacher_delta[direction_valid]
        direction_error = 1.0 - F.cosine_similarity(
            pred_direction, teacher_direction, dim=-1, eps=1e-6
        )
        if config.teacher_direction_mode == "motion_weighted":
            direction_weight = (
                teacher_norm[direction_valid] / float(config.teacher_direction_gate_scale)
            ).clamp(max=1.0)
            direction = (direction_error * direction_weight).mean()
        else:
            direction = direction_error.mean()
    else:
        direction = prediction.sum() * 0.0
    if bool(valid.any()):
        pred_valid = pred_delta[valid]
        teacher_valid = teacher_delta[valid]
        magnitude = F.smooth_l1_loss(
            torch.log1p(torch.linalg.vector_norm(pred_valid, dim=-1)),
            torch.log1p(torch.linalg.vector_norm(teacher_valid, dim=-1)),
        )
    else:
        magnitude = prediction.sum() * 0.0

    total = (
        config.teacher_anchor_align_weight * align
        + config.teacher_anchor_pred_to_teacher_weight * pred_to_teacher
        + config.teacher_anchor_teacher_to_pred_weight * teacher_to_pred
        + config.teacher_direction_weight * direction
        + config.teacher_magnitude_weight * magnitude
    )
    return TeacherFidelityBreakdown(
        total, align, pred_to_teacher, teacher_to_pred, direction, magnitude
    )


@dataclass
class GTRefinementBreakdown:
    total: torch.Tensor
    precision: torch.Tensor
    recall: torch.Tensor
    surface: torch.Tensor
    fine_f1: torch.Tensor
    anchor: torch.Tensor
    tail: torch.Tensor
    voxel_dice: torch.Tensor
    occupied_count: torch.Tensor
    density_collision: torch.Tensor
    sparse_support: torch.Tensor
    sliced_ot: torch.Tensor
    keypoint_coverage: torch.Tensor
    remote_coverage: torch.Tensor
    edge_length: torch.Tensor
    corner_angle: torch.Tensor
    diagnostics: Dict[str, torch.Tensor]

    def detached_scalars(self) -> Dict[str, torch.Tensor]:
        values = {
            "total": self.total.detach(),
            "precision": self.precision.detach(),
            "recall": self.recall.detach(),
            "surface": self.surface.detach(),
            "fine_f1": self.fine_f1.detach(),
            "anchor": self.anchor.detach(),
            "tail": self.tail.detach(),
            "voxel_dice": self.voxel_dice.detach(),
            "occupied_count": self.occupied_count.detach(),
            "density_collision": self.density_collision.detach(),
            "sparse_support": self.sparse_support.detach(),
            "sliced_ot": self.sliced_ot.detach(),
            "keypoint_coverage": self.keypoint_coverage.detach(),
            "remote_coverage": self.remote_coverage.detach(),
            "edge_length": self.edge_length.detach(),
            "corner_angle": self.corner_angle.detach(),
        }
        values.update({name: value.detach() for name, value in self.diagnostics.items()})
        return values

    def weighted_components(self, config: LossConfig) -> Dict[str, torch.Tensor]:
        return {
            "voxel_dice": float(config.voxel_dice_weight) * self.voxel_dice,
            "occupied_count": float(config.occupied_count_weight) * self.occupied_count,
            "density_collision": float(config.density_collision_weight) * self.density_collision,
            "sparse_support": float(config.sparse_support_weight) * self.sparse_support,
            "sliced_ot": float(config.sliced_ot_weight) * self.sliced_ot,
            "keypoint_coverage": float(config.keypoint_coverage_weight) * self.keypoint_coverage,
            "remote_coverage": float(config.remote_coverage_weight) * self.remote_coverage,
            "edge_length": float(config.edge_length_weight) * self.edge_length,
            "corner_angle": float(config.corner_angle_weight) * self.corner_angle,
        }


def gt_refinement_loss(
    prediction: torch.Tensor,
    ground_truth: torch.Tensor,
    config: LossConfig,
    teacher: Optional[torch.Tensor] = None,
    geometry: Optional[Dict[str, torch.Tensor]] = None,
    max_range: float = 50.0,
) -> GTRefinementBreakdown:
    """Legacy nearest-surface loss or detail-aligned symmetric occupancy surrogate."""
    matched_gt = nearest_target_tensor(
        prediction, ground_truth, workers=config.nearest_neighbor_workers
    ).detach()
    precision = F.smooth_l1_loss(prediction, matched_gt)
    matched_prediction = nearest_target_tensor(
        ground_truth, prediction, workers=config.nearest_neighbor_workers
    )
    recall = F.smooth_l1_loss(matched_prediction, ground_truth.detach())
    nearest_distance = torch.linalg.vector_norm(prediction - matched_gt, dim=-1)
    reverse_distance = torch.linalg.vector_norm(
        matched_prediction - ground_truth.detach(), dim=-1
    )
    temperature = float(config.gt_surface_temperature)
    surface = prediction.sum() * 0.0
    for threshold, weight in zip(
        config.gt_surface_thresholds, config.gt_surface_threshold_weights
    ):
        surface = surface + float(weight) * (
            temperature
            * F.softplus((nearest_distance - float(threshold)) / temperature)
        ).mean()
    zero = prediction.sum() * 0.0
    if config.gt_refine_mode == "legacy":
        base_total = (
            config.gt_precision_weight * precision
            + config.gt_recall_weight * recall
            + config.gt_surface_weight * surface
        )
        fine_f1 = zero
        anchor = zero
        tail = zero
    else:
        fine_f1 = zero
        for threshold, weight in zip(
            config.gt_surface_thresholds, config.gt_surface_threshold_weights
        ):
            soft_precision = torch.sigmoid(
                (float(threshold) - nearest_distance) / temperature
            ).mean()
            soft_recall = torch.sigmoid(
                (float(threshold) - reverse_distance) / temperature
            ).mean()
            soft_f1 = (
                2.0 * soft_precision * soft_recall
                / (soft_precision + soft_recall).clamp_min(1e-6)
            )
            fine_f1 = fine_f1 + float(weight) * (1.0 - soft_f1)

        if teacher is None:
            raise ValueError("balanced_detail GT refinement requires the aligned teacher cloud")
        teacher_detached = teacher.detach()
        matched_teacher = nearest_target_tensor(
            prediction, teacher_detached, workers=config.nearest_neighbor_workers
        ).detach()
        teacher_matched_gt = nearest_target_tensor(
            matched_teacher, ground_truth, workers=config.nearest_neighbor_workers
        ).detach()
        teacher_correction = teacher_matched_gt - matched_teacher
        teacher_distance = torch.linalg.vector_norm(teacher_correction, dim=-1)
        clipped_scale = (
            float(config.gt_teacher_correction_clip)
            / teacher_distance.clamp_min(1e-6)
        ).clamp(max=1.0)
        corrected_teacher = matched_teacher + teacher_correction * clipped_scale.unsqueeze(-1)
        anchor_target = torch.where(
            (teacher_distance <= float(config.gt_teacher_keep_radius)).unsqueeze(-1),
            matched_teacher,
            corrected_teacher,
        )
        anchor = F.smooth_l1_loss(prediction, anchor_target)
        tail_clip = float(config.gt_tail_clip)
        tail = 0.5 * (
            nearest_distance.clamp(max=tail_clip).mean()
            + reverse_distance.clamp(max=tail_clip).mean()
        )
        base_total = (
            float(config.gt_detail_weight)
            * (
                float(config.gt_detail_f1_weight) * fine_f1
                + float(config.gt_detail_anchor_weight) * anchor
                + float(config.gt_detail_tail_weight) * tail
            )
        )
    occupancy_active = any(
        weight > 0
        for weight in (
            config.voxel_dice_weight,
            config.occupied_count_weight,
            config.density_collision_weight,
        )
    )
    geometry_active = any(
        weight > 0
        for weight in (
            config.keypoint_coverage_weight,
            config.remote_coverage_weight,
            config.edge_length_weight,
            config.corner_angle_weight,
        )
    )
    details = detail_geometry_losses(
        prediction,
        ground_truth,
        geometry if geometry_active else None,
        config.voxel_sizes,
        config.voxel_scale_weights,
        max_range,
        config.sliced_ot_voxel_size,
        config.sliced_ot_representative_points,
        config.sliced_ot_projection_directions,
        compute_occupancy=occupancy_active,
        compute_ot=config.sliced_ot_weight > 0,
        keypoint_mode=config.keypoint_coverage_mode,
        keypoint_threshold=config.keypoint_coverage_threshold,
        keypoint_candidate_k=config.keypoint_candidate_k,
        remote_coverage_weight=config.remote_coverage_weight,
        remote_coverage_threshold=config.remote_coverage_threshold,
        remote_coverage_max_distance=config.remote_coverage_max_distance,
        remote_coverage_voxel_size=config.remote_coverage_voxel_size,
        remote_coverage_points=config.remote_coverage_points,
    )
    if config.sparse_support_weight > 0:
        sparse_support, support_diagnostics = sparse_support_calibration_loss(
            prediction,
            ground_truth,
            config.voxel_sizes,
            config.voxel_scale_weights,
            max_range,
            config.sparse_support_focal_gamma,
            config.sparse_support_density_margin,
        )
        details.diagnostics.update(support_diagnostics)
    else:
        sparse_support = zero
    weighted = {
        "voxel_dice": float(config.voxel_dice_weight) * details.voxel_dice,
        "occupied_count": float(config.occupied_count_weight) * details.occupied_count,
        "density_collision": float(config.density_collision_weight) * details.density_collision,
        "sparse_support": float(config.sparse_support_weight) * sparse_support,
        "sliced_ot": float(config.sliced_ot_weight) * details.sliced_ot,
        "keypoint_coverage": float(config.keypoint_coverage_weight) * details.keypoint_coverage,
        "remote_coverage": float(config.remote_coverage_weight) * details.remote_coverage,
        "edge_length": float(config.edge_length_weight) * details.edge_length,
        "corner_angle": float(config.corner_angle_weight) * details.corner_angle,
    }
    total = base_total + sum(weighted.values(), zero)
    return GTRefinementBreakdown(
        total, precision, recall, surface, fine_f1, anchor, tail,
        details.voxel_dice, details.occupied_count, details.density_collision,
        sparse_support,
        details.sliced_ot, details.keypoint_coverage, details.edge_length,
        details.remote_coverage, details.corner_angle, details.diagnostics,
    )


def gt_coverage_loss(
    prediction: torch.Tensor,
    ground_truth: torch.Tensor,
    config: LossConfig,
) -> torch.Tensor:
    if config.gt_coverage_weight <= 0:
        return torch.zeros((), device=prediction.device, dtype=prediction.dtype)
    matched = nearest_target_tensor(
        ground_truth,
        prediction,
        workers=config.nearest_neighbor_workers,
    )
    # Keep the selected prediction attached for GT grounding gradients.
    return F.smooth_l1_loss(matched, ground_truth)
