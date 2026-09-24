from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar

import yaml


ROOT = Path(__file__).resolve().parents[1]
T = TypeVar("T")


@dataclass
class PathsConfig:
    artifacts: str = "artifacts"
    runs: str = "runs"
    outputs: str = "outputs"
    lidiff_root: str = str(ROOT.parent / "LiDiff")
    lidpm_root: str = str(ROOT.parent / "LiDPM")
    semantic_kitti_root: str = str(ROOT.parent / "SemanticKITTI")


@dataclass
class TeacherConfig:
    name: str = "lidiff"
    checkpoint: Optional[str] = None
    refine_checkpoint: Optional[str] = None
    denoising_steps: int = 50
    starting_point: int = 1000
    cond_weight: float = 6.0
    duplication_factor: int = 10
    vehicle_radius: float = 3.5
    vehicle_disc_points: int = 1000
    lidar_height: float = 1.73

    def __post_init__(self) -> None:
        if self.name not in {"lidiff", "lidpm"}:
            raise ValueError("teacher.name must be lidiff or lidpm")
        if self.denoising_steps < 1 or self.starting_point < 2:
            raise ValueError("teacher denoising_steps and starting_point must be positive")
        if self.cond_weight < 0:
            raise ValueError("teacher.cond_weight must be non-negative")
        if self.duplication_factor < 1 or self.vehicle_disc_points < 0:
            raise ValueError("teacher point-count controls are invalid")
        if self.vehicle_radius <= 0 or self.lidar_height <= 0:
            raise ValueError("teacher vehicle geometry controls must be positive")


@dataclass
class DataConfig:
    resolution: float = 0.05
    num_points: int = 180000
    max_range: float = 50.0
    dataset_norm: bool = False
    std_axis_norm: bool = False
    train_sequences: List[str] = field(
        default_factory=lambda: ["00", "01", "02", "03", "04", "05", "06", "07", "09", "10"]
    )
    validation_sequences: List[str] = field(default_factory=lambda: ["08"])
    test_sequences: List[str] = field(
        default_factory=lambda: ["11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21"]
    )
    train_frames_per_sequence: int = 100
    validation_frames_per_sequence: int = 20
    test_frames_per_sequence: int = 1
    trajectory_dir: str = "teacher_trajectories/lidiff_T50"
    trajectory_quality_report: Optional[str] = "teacher_trajectories/lidiff_T50/trajectory_sanitize_r80.json"
    base_cache_dir: Optional[str] = "base_cache/semantic_kitti_180k_r50"
    geometry_sidecar_dir: Optional[str] = "geometry_sidecars/semantic_kitti_180k_r50_v1"
    geometry_sidecar_required: bool = False
    state_sanitize_mode: Optional[str] = "particle_resample"
    state_sanitize_radius: Optional[float] = 80.0
    state_sanitize_min_valid_particles: int = 120000
    state_sanitize_required: bool = True
    use_state_mmap: bool = True


@dataclass
class ModelConfig:
    variant: str = "radius_attn"
    transition_parameterization: str = "sigma_ctm"
    out_dim: int = 96
    attention_layers: List[str] = field(default_factory=lambda: ["x4"])
    attention_heads: int = 4
    attention_dim: int = 128
    attention_min_k: int = 8
    attention_max_k: int = 64
    attention_use_local_closest: bool = True
    attention_visibility_gate: bool = False
    attention_visibility_ratio: float = 0.35
    attention_visibility_softness: float = 0.10
    drift_radius_path: Optional[str] = "teacher_trajectories/lidiff_T50/drift_radius_p95_margin05.json"
    drift_radius_margin: float = 0.5
    target_model: bool = True
    target_ema_rate: float = 0.999
    exact_candidate_k: int = 8
    exact_fine_k: int = 4
    exact_hidden_dim: int = 128
    exact_pair_dim: int = 128
    exact_step_limit: float = 2.0
    exact_fine_limit: float = 0.5
    exact_ray_height: int = 64
    exact_ray_width: int = 2048
    exact_ray_fov_up: float = 3.0
    exact_ray_fov_down: float = -25.0
    exact_ray_surface_margin: float = 0.30
    exact_ray_softness: float = 0.10
    exact_enable_fine: bool = True
    exact_enable_router: bool = True
    exact_use_static_nn: bool = False

    def __post_init__(self) -> None:
        if self.variant not in {"concat_ts", "radius_attn", "exact_path_recurrent"}:
            raise ValueError("model.variant must be concat_ts, radius_attn, or exact_path_recurrent")
        if self.transition_parameterization not in {"sigma_ctm", "alpha_sigma_transition", "direct_displacement"}:
            raise ValueError(
                "model.transition_parameterization must be sigma_ctm or direct_displacement"
            )
        if not 0.0 <= self.target_ema_rate < 1.0:
            raise ValueError("model.target_ema_rate must be in [0, 1)")
        if self.attention_dim % self.attention_heads:
            raise ValueError("model.attention_dim must be divisible by model.attention_heads")
        if not 0.0 < self.attention_visibility_ratio <= 1.0:
            raise ValueError("model.attention_visibility_ratio must be in (0, 1]")
        if not 0.0 < self.attention_visibility_softness < self.attention_visibility_ratio:
            raise ValueError(
                "model.attention_visibility_softness must be positive and smaller than attention_visibility_ratio"
            )
        unknown = set(self.attention_layers) - {"x3", "x4"}
        if unknown:
            raise ValueError("model.attention_layers contains unsupported values: %s" % sorted(unknown))
        if self.exact_candidate_k < 1 or self.exact_fine_k < 1:
            raise ValueError("exact matcher K values must be positive")
        if self.exact_hidden_dim < 8 or self.exact_pair_dim < 8:
            raise ValueError("exact matcher hidden dimensions must be at least 8")
        if self.exact_step_limit <= 0 or self.exact_fine_limit <= 0:
            raise ValueError("exact matcher displacement limits must be positive")
        if self.exact_ray_height < 1 or self.exact_ray_width < 1:
            raise ValueError("exact matcher ray image dimensions must be positive")
        if self.exact_ray_softness <= 0 or self.exact_ray_surface_margin <= 0:
            raise ValueError("exact matcher ray margins must be positive")


@dataclass
class SamplerConfig:
    train: str = "ctm_random"
    validation: str = "validation_interval"
    teacher_steps: int = 50
    train_timesteps: int = 1000
    noise_schedule: str = "lidiff_linear"
    beta_start: float = 3.5e-5
    beta_end: float = 7.0e-3
    diffusion_timesteps: int = 1000
    random_dt_max: Optional[int] = 50
    random_dt_strategy: str = "weighted"
    random_dt_weight_power: float = 1.0
    random_s_strategy: str = "uniform"
    curriculum_alpha: float = 0.5
    curriculum_delta: float = 0.02
    curriculum_rho: float = 1.5
    curriculum_full_tau: float = 0.5
    curriculum_tau_mode: str = "epoch"
    curriculum_total_epochs: Optional[int] = None
    curriculum_total_samples: Optional[int] = None
    curriculum_eta0: float = 2.0
    rollout_anchor_probability: float = 0.6
    teacher_dt_max: int = 13
    teacher_dt_weight_power: float = 1.0
    validation_gaps: List[int] = field(default_factory=lambda: [1, 5, 13, 25, 50])
    validation_tdt_mode: str = "end"
    validation_repeat_first_frame: bool = True
    validation_repeat_count: int = 10
    fixed_triplet: Optional[List[int]] = None
    local_path_gaps: List[int] = field(default_factory=lambda: [1, 3, 5])
    deployment_path_probability: float = 0.8

    def __post_init__(self) -> None:
        names = {
            "ctm_random", "interval_curriculum", "rollout_anchor", "fixed",
            "validation_interval", "direct_validation", "direct_local", "direct_mixed", "direct_on_policy",
        }
        if self.train not in names or self.validation not in names:
            raise ValueError("sampler train/validation value is unsupported")
        if self.random_dt_strategy not in {"weighted", "uniform", "fixed"}:
            raise ValueError("sampler.random_dt_strategy must be weighted, uniform, or fixed")
        if self.random_s_strategy not in {"uniform", "smallest"}:
            raise ValueError("sampler.random_s_strategy must be uniform or smallest")
        if self.curriculum_tau_mode not in {"epoch", "sample"}:
            raise ValueError("sampler.curriculum_tau_mode must be epoch or sample")
        if self.validation_tdt_mode not in {"end", "mid", "next"}:
            raise ValueError("sampler.validation_tdt_mode must be end, mid, or next")
        if "fixed" in {self.train, self.validation} and (
            self.fixed_triplet is None or len(self.fixed_triplet) != 3
        ):
            raise ValueError("sampler.fixed_triplet=[t, t_dt, s] is required for the fixed sampler")
        if self.teacher_steps < 1:
            raise ValueError("sampler.teacher_steps must be positive")
        if not self.local_path_gaps or any(int(gap) < 1 for gap in self.local_path_gaps):
            raise ValueError("sampler.local_path_gaps must contain positive gaps")
        if not 0.0 <= self.deployment_path_probability <= 1.0:
            raise ValueError("sampler.deployment_path_probability must be in [0, 1]")
        if self.noise_schedule not in {"lidiff_linear", "lidpm_truncated_linear"}:
            raise ValueError(
                "sampler.noise_schedule must be lidiff_linear or lidpm_truncated_linear"
            )
        if self.diffusion_timesteps != self.train_timesteps:
            raise ValueError("sampler.diffusion_timesteps must match sampler.train_timesteps")
        if not 0.0 < self.beta_start < self.beta_end < 1.0:
            raise ValueError("sampler beta values must satisfy 0 < beta_start < beta_end < 1")


@dataclass
class LossConfig:
    training_objective: str = "legacy_ctm"
    path_huber_beta: float = 0.1
    path_all_weight: float = 0.5
    path_motion_weight: float = 0.2
    path_density_weight: float = 0.2
    path_partial_distance_weight: float = 0.1
    path_density_voxel_size: float = 0.2
    path_micro_weight: float = 0.5
    path_micro_direction_weight: float = 0.1
    path_free_space_weight: float = 0.05
    direct_gt_scale_override: Optional[float] = None
    target_mode: str = "hybrid_cloud"
    align_weight: float = 1.0
    pred_to_teacher_weight: float = 0.25
    teacher_to_pred_weight: float = 0.5
    teacher_coverage_points: int = 0
    gt_coverage_weight: float = 0.0
    teacher_anchor_align_weight: float = 1.0
    teacher_anchor_pred_to_teacher_weight: float = 2.0
    teacher_anchor_teacher_to_pred_weight: float = 0.25
    teacher_direction_weight: float = 0.25
    teacher_magnitude_weight: float = 0.25
    teacher_min_displacement: float = 0.05
    teacher_direction_mode: str = "hard_mask"
    teacher_direction_gate_scale: float = 0.2
    teacher_fidelity_epochs: int = 8
    gt_refine_ramp_epochs: int = 2
    gt_refine_schedule: str = "linear"
    gt_refine_max_scale: float = 1.0
    gt_refine_mode: str = "legacy"
    gt_precision_weight: float = 1.0
    gt_recall_weight: float = 0.05
    gt_surface_weight: float = 1.0
    gt_surface_thresholds: List[float] = field(default_factory=lambda: [0.1, 0.2, 0.5])
    gt_surface_threshold_weights: List[float] = field(default_factory=lambda: [0.5, 0.3, 0.2])
    gt_surface_temperature: float = 0.02
    gt_detail_weight: float = 1.0
    gt_detail_f1_weight: float = 1.0
    gt_detail_anchor_weight: float = 1.0
    gt_detail_tail_weight: float = 0.1
    gt_teacher_keep_radius: float = 0.2
    gt_teacher_correction_clip: float = 0.5
    gt_tail_clip: float = 1.0
    gt_rollout_segment_mode: str = "terminal"
    gt_on_policy_anchor_weight: float = 1.0
    voxel_sizes: List[float] = field(default_factory=lambda: [0.1, 0.2])
    voxel_scale_weights: List[float] = field(default_factory=lambda: [0.7, 0.3])
    voxel_dice_weight: float = 0.0
    occupied_count_weight: float = 0.0
    density_collision_weight: float = 0.0
    sparse_support_weight: float = 0.0
    sparse_support_focal_gamma: float = 2.0
    sparse_support_density_margin: float = 0.09531
    sliced_ot_weight: float = 0.0
    sliced_ot_voxel_size: float = 0.2
    sliced_ot_representative_points: int = 1024
    sliced_ot_projection_directions: int = 32
    keypoint_coverage_weight: float = 0.0
    keypoint_coverage_mode: str = "nearest"
    keypoint_coverage_threshold: float = 0.2
    keypoint_candidate_k: int = 16
    remote_coverage_weight: float = 0.0
    remote_coverage_points: int = 512
    remote_coverage_threshold: float = 0.5
    remote_coverage_max_distance: float = 2.0
    remote_coverage_voxel_size: float = 0.2
    edge_length_weight: float = 0.0
    corner_angle_weight: float = 0.0
    dsm_weight: float = 0.2
    rollout_reentry_weight: float = 0.5
    nearest_neighbor_workers: int = 1

    def __post_init__(self) -> None:
        if self.training_objective not in {
            "legacy_ctm",
            "triplet_consistency",
            "direct_path",
        }:
            raise ValueError(
                "loss.training_objective must be legacy_ctm, "
                "triplet_consistency, or direct_path"
            )
        if self.path_huber_beta <= 0 or self.path_density_voxel_size <= 0:
            raise ValueError("loss direct-path scales must be positive")
        path_weights = (
            self.path_all_weight,
            self.path_motion_weight,
            self.path_density_weight,
            self.path_partial_distance_weight,
        )
        if any(value < 0 for value in path_weights) or sum(path_weights) <= 0:
            raise ValueError("loss direct-path weights must be non-negative with positive sum")
        if min(self.path_micro_weight, self.path_micro_direction_weight, self.path_free_space_weight) < 0:
            raise ValueError("exact path auxiliary weights must be non-negative")
        if self.direct_gt_scale_override is not None and not 0.0 <= self.direct_gt_scale_override <= 1.0:
            raise ValueError("loss.direct_gt_scale_override must be in [0, 1]")
        if self.gt_refine_schedule not in {"linear", "cosine"}:
            raise ValueError("loss.gt_refine_schedule must be linear or cosine")
        if not 0.0 <= self.gt_refine_max_scale <= 1.0:
            raise ValueError("loss.gt_refine_max_scale must be in [0, 1]")
        if self.target_mode not in {"aligned_delta", "nn_cloud", "hybrid_cloud"}:
            raise ValueError("loss.target_mode must be aligned_delta, nn_cloud, or hybrid_cloud")
        for item in (
            self.align_weight,
            self.pred_to_teacher_weight,
            self.teacher_to_pred_weight,
            self.gt_coverage_weight,
            self.teacher_anchor_align_weight,
            self.teacher_anchor_pred_to_teacher_weight,
            self.teacher_anchor_teacher_to_pred_weight,
            self.teacher_direction_weight,
            self.teacher_magnitude_weight,
            self.gt_precision_weight,
            self.gt_recall_weight,
            self.gt_surface_weight,
            self.gt_detail_weight,
            self.gt_detail_f1_weight,
            self.gt_detail_anchor_weight,
            self.gt_detail_tail_weight,
            self.gt_on_policy_anchor_weight,
            self.voxel_dice_weight,
            self.occupied_count_weight,
            self.density_collision_weight,
            self.sparse_support_weight,
            self.sliced_ot_weight,
            self.keypoint_coverage_weight,
            self.remote_coverage_weight,
            self.edge_length_weight,
            self.corner_angle_weight,
            self.dsm_weight,
            self.rollout_reentry_weight,
        ):
            if item < 0:
                raise ValueError("loss weights must be non-negative")
        if self.teacher_min_displacement < 0:
            raise ValueError("loss.teacher_min_displacement must be non-negative")
        if self.teacher_direction_mode not in {"hard_mask", "motion_weighted"}:
            raise ValueError("loss.teacher_direction_mode must be hard_mask or motion_weighted")
        if self.teacher_direction_gate_scale <= 0:
            raise ValueError("loss.teacher_direction_gate_scale must be positive")
        if self.teacher_fidelity_epochs < 0 or self.gt_refine_ramp_epochs < 1:
            raise ValueError("loss stage epoch counts are invalid")
        if self.gt_refine_mode not in {"legacy", "balanced_detail"}:
            raise ValueError("loss.gt_refine_mode must be legacy or balanced_detail")
        if self.gt_rollout_segment_mode not in {"terminal", "on_policy", "balanced_cycle"}:
            raise ValueError("loss.gt_rollout_segment_mode must be terminal, on_policy, or balanced_cycle")
        if self.keypoint_coverage_mode not in {"nearest", "uncovered_unique"}:
            raise ValueError("loss.keypoint_coverage_mode must be nearest or uncovered_unique")
        if self.keypoint_coverage_threshold <= 0:
            raise ValueError("loss.keypoint_coverage_threshold must be positive")
        if self.keypoint_candidate_k < 1:
            raise ValueError("loss.keypoint_candidate_k must be positive")
        if self.remote_coverage_weight < 0 or self.remote_coverage_points < 1:
            raise ValueError("remote coverage weight/points are invalid")
        if self.remote_coverage_threshold <= 0 or self.remote_coverage_max_distance <= self.remote_coverage_threshold or self.remote_coverage_voxel_size <= 0:
            raise ValueError("remote coverage distance/voxel settings are invalid")
        if self.sparse_support_focal_gamma < 0 or self.sparse_support_density_margin < 0:
            raise ValueError("loss sparse support parameters must be non-negative")
        if len(self.gt_surface_thresholds) != len(self.gt_surface_threshold_weights):
            raise ValueError("loss GT surface thresholds and weights must have equal length")
        if not self.gt_surface_thresholds or any(value <= 0 for value in self.gt_surface_thresholds):
            raise ValueError("loss.gt_surface_thresholds must be positive")
        if any(value < 0 for value in self.gt_surface_threshold_weights):
            raise ValueError("loss.gt_surface_threshold_weights must be non-negative")
        if self.gt_surface_temperature <= 0:
            raise ValueError("loss.gt_surface_temperature must be positive")
        if self.gt_teacher_keep_radius <= 0 or self.gt_teacher_correction_clip <= 0:
            raise ValueError("loss GT teacher radii must be positive")
        if self.gt_tail_clip <= 0:
            raise ValueError("loss.gt_tail_clip must be positive")
        if len(self.voxel_sizes) != len(self.voxel_scale_weights) or not self.voxel_sizes:
            raise ValueError("loss voxel sizes and scale weights must be non-empty and equal length")
        if any(value <= 0 for value in self.voxel_sizes):
            raise ValueError("loss.voxel_sizes must be positive")
        if any(value < 0 for value in self.voxel_scale_weights) or sum(self.voxel_scale_weights) <= 0:
            raise ValueError("loss.voxel_scale_weights must be non-negative with positive sum")
        if self.sliced_ot_voxel_size <= 0:
            raise ValueError("loss.sliced_ot_voxel_size must be positive")
        if self.sliced_ot_representative_points < 1 or self.sliced_ot_projection_directions < 1:
            raise ValueError("loss sliced OT counts must be positive")


@dataclass
class TrainerConfig:
    seed: int = 42
    gpus: List[int] = field(default_factory=lambda: [0])
    batch_size: int = 2
    num_workers: int = 2
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2
    shuffle: bool = True
    max_epochs: int = 20
    max_steps: Optional[int] = None
    learning_rate: float = 0.0001
    weight_decay: float = 0.0
    gradient_clip_norm: float = 10.0
    precision: str = "32-true"
    lr_schedule: str = "half_cosine"
    lr_step_epochs: int = 2
    lr_gamma: float = 0.8
    lr_decay_start_fraction: float = 0.5
    lr_min_factor: float = 0.2
    validate_before_fit: bool = True
    validation_interval_batches: Optional[int] = None
    validation_every_n_epochs: int = 1
    validation_batch_size: int = 1
    validation_num_workers: int = 0
    checkpoint_monitor: str = "val/gt_chamfer"
    checkpoint_mode: str = "min"
    checkpoint_top_k: int = 5
    checkpoint_save_last: bool = True
    initialize_checkpoint: Optional[str] = None
    resume_checkpoint: Optional[str] = None
    initialize_target_mode: str = "preserve_checkpoint_ema"
    # Exact recurrent/legacy CTM can legitimately leave branch-specific
    # parameters unused on an individual sparse batch.  Keep the default
    # strict for the compact flow, and opt in explicitly per YAML when needed.
    find_unused_parameters: bool = False
    clear_sparse_state_between_losses: bool = True
    empty_cuda_cache_interval: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.gpus, list) or not self.gpus:
            raise TypeError("trainer.gpus must be a non-empty list, for example [0] or [0, 1]")
        if any(not isinstance(device, int) or isinstance(device, bool) or device < 0 for device in self.gpus):
            raise ValueError("trainer.gpus entries must be non-negative integer device ids")
        if len(set(self.gpus)) != len(self.gpus):
            raise ValueError("trainer.gpus must not contain duplicate device ids")
        if self.lr_schedule not in {"step", "half_cosine", "linear", "none"}:
            raise ValueError("trainer.lr_schedule is unsupported")
        if self.checkpoint_mode not in {"min", "max"}:
            raise ValueError("trainer.checkpoint_mode must be min or max")
        if self.validation_interval_batches is not None and self.validation_interval_batches < 1:
            raise ValueError("trainer.validation_interval_batches must be null or positive")
        if (
            self.validation_every_n_epochs < 1
            or self.validation_batch_size < 1
            or self.validation_num_workers < 0
        ):
            raise ValueError("trainer validation cadence/workers are invalid")
        if self.empty_cuda_cache_interval < 0:
            raise ValueError("trainer.empty_cuda_cache_interval must be >= 0")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("trainer.max_steps must be null or positive")
        if self.initialize_checkpoint and self.resume_checkpoint:
            raise ValueError(
                "trainer.initialize_checkpoint and trainer.resume_checkpoint are mutually exclusive"
            )
        if self.initialize_target_mode not in {"preserve_checkpoint_ema", "copy_student"}:
            raise ValueError("trainer.initialize_target_mode must be preserve_checkpoint_ema or copy_student")
        if self.gradient_clip_norm <= 0:
            raise ValueError("trainer.gradient_clip_norm must be positive")
        if self.precision != "32-true":
            raise ValueError("Only trainer.precision=32-true is supported by the local MinkowskiEngine build")


@dataclass
class EvalConfig:
    sample_steps: int = 4
    compare_steps: List[int] = field(default_factory=lambda: [1, 2, 4])
    model_source: str = "target"
    compare_student_during_validation: bool = True
    max_batches: Optional[int] = None
    save_ply: bool = False
    jsd_bev: bool = True
    # Fan et al. ApproxMatch; 64 points is calibrated to ScoreLiDAR's LiDiff EMD.
    emd_points: int = 64

    def __post_init__(self) -> None:
        if self.model_source not in {"student", "target"}:
            raise ValueError("eval.model_source must be student or target")


@dataclass
class ProjectConfig:
    experiment: str = "trajsculpt_ctm"
    paths: PathsConfig = field(default_factory=PathsConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        if self.eval.model_source == "target" and not self.model.target_model:
            raise ValueError("eval.model_source=target requires model.target_model=true")
        if self.data.state_sanitize_required and self.data.state_sanitize_mode != "particle_resample":
            raise ValueError("sanitized states require data.state_sanitize_mode=particle_resample")
        if self.teacher.name == "lidpm":
            if self.teacher.denoising_steps != self.sampler.teacher_steps:
                raise ValueError("teacher.denoising_steps must match sampler.teacher_steps")
            if self.teacher.checkpoint is None:
                raise ValueError("teacher.checkpoint is required for LIDPM")
            if self.teacher.denoising_steps != 20 or self.teacher.starting_point != 300:
                raise ValueError("LIDPM requires the official 20-step, starting_point=300 protocol")
            if self.sampler.train_timesteps != 300 or self.sampler.diffusion_timesteps != 300:
                raise ValueError("LIDPM requires 300 train/diffusion timesteps")
            if self.sampler.noise_schedule != "lidpm_truncated_linear":
                raise ValueError("LIDPM requires sampler.noise_schedule=lidpm_truncated_linear")
            if self.data.num_points != 180000 or self.teacher.duplication_factor != 10:
                raise ValueError("LIDPM requires num_points=180000 and duplication_factor=10")
            if abs(self.data.max_range - 50.0) > 1e-12:
                raise ValueError("LIDPM official radius preprocessing requires data.max_range=50")
            if (
                abs(self.teacher.vehicle_radius - 3.5) > 1e-12
                or self.teacher.vehicle_disc_points != 1000
                or abs(self.teacher.lidar_height - 1.73) > 1e-12
            ):
                raise ValueError(
                    "LIDPM requires the official 3.5 m / 1000 point / 1.73 m vehicle-disc protocol"
                )
            if abs(self.sampler.beta_start - 3.5e-5) > 1e-12:
                raise ValueError("LIDPM sampler.beta_start does not match the checkpoint schedule")
            expected_beta_end = 0.002126591745764017
            if abs(self.sampler.beta_end - expected_beta_end) > 1e-12:
                raise ValueError("LIDPM sampler.beta_end does not match the official truncated schedule")
        if self.loss.keypoint_coverage_mode == "uncovered_unique" or self.loss.remote_coverage_weight > 0:
            if self.teacher.name != "lidpm":
                raise ValueError("uncovered_unique keypoint coverage is restricted to LIDPM")
            if self.model.variant != "exact_path_recurrent":
                raise ValueError("uncovered_unique keypoint coverage requires exact_path_recurrent")
            if self.loss.training_objective != "triplet_consistency":
                raise ValueError("uncovered_unique keypoint coverage requires triplet_consistency")
            if self.loss.gt_refine_mode != "legacy" or self.loss.gt_rollout_segment_mode != "terminal":
                raise ValueError("uncovered_unique keypoint coverage requires legacy terminal GT refinement")

    def path(self, value: Optional[str], under_artifacts: bool = False) -> Optional[Path]:
        if value is None:
            return None
        candidate = Path(os.path.expandvars(os.path.expanduser(value)))
        if candidate.is_absolute():
            return candidate
        base = self.path(self.paths.artifacts) if under_artifacts else ROOT
        return (base / candidate).resolve()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_legacy_dict(self) -> Dict[str, Any]:
        """Boundary adapter for the LiDiff dataset and sparse-network interfaces."""
        trajectory_dir = self.path(self.data.trajectory_dir, under_artifacts=True)
        quality = self.path(self.data.trajectory_quality_report, under_artifacts=True)
        base_cache = self.path(self.data.base_cache_dir, under_artifacts=True)
        geometry_sidecars = self.path(self.data.geometry_sidecar_dir, under_artifacts=True)
        drift_radius = self.path(self.model.drift_radius_path, under_artifacts=True)
        return {
            "experiment": {"id": self.experiment},
            "data": {
                "data_dir": str(self.path(self.paths.semantic_kitti_root)),
                "resolution": self.data.resolution,
                "dataloader": "KITTI",
                "split": "train",
                "train": self.data.train_sequences,
                "validation": self.data.validation_sequences,
                "test": self.data.test_sequences,
                "num_points": self.data.num_points,
                "max_range": self.data.max_range,
                "dataset_norm": self.data.dataset_norm,
                "std_axis_norm": self.data.std_axis_norm,
                "split_sample_limits": {
                    "train": self.data.train_frames_per_sequence,
                    "validation": self.data.validation_frames_per_sequence,
                    "test": self.data.test_frames_per_sequence,
                },
            },
            "train": {
                "n_gpus": len(self.trainer.gpus),
                "num_workers": self.trainer.num_workers,
                "pin_memory": self.trainer.pin_memory,
                "persistent_workers": self.trainer.persistent_workers,
                "prefetch_factor": self.trainer.prefetch_factor,
                "max_epoch": self.trainer.max_epochs,
                "seed": self.trainer.seed,
                "lr": self.trainer.learning_rate,
                "lr_decay_type": self.trainer.lr_schedule,
                "lr_decay_step_epochs": self.trainer.lr_step_epochs,
                "lr_decay_gamma": self.trainer.lr_gamma,
                "lr_decay_start_fraction": self.trainer.lr_decay_start_fraction,
                "lr_decay_min_factor": self.trainer.lr_min_factor,
                "weight_decay": self.trainer.weight_decay,
                "gradient_clip_norm": self.trainer.gradient_clip_norm,
                "batch_size": self.trainer.batch_size,
                "precision": self.trainer.precision,
                "shuffle": self.trainer.shuffle,
                "val_check_interval": self.trainer.validation_interval_batches,
                "validation_every_n_epochs": self.trainer.validation_every_n_epochs,
                "validation_batch_size": self.trainer.validation_batch_size,
                "validation_num_workers": self.trainer.validation_num_workers,
                "validate_before_fit": self.trainer.validate_before_fit,
                "checkpoint_monitor": self.trainer.checkpoint_monitor,
                "checkpoint_mode": self.trainer.checkpoint_mode,
                "checkpoint_save_top_k": self.trainer.checkpoint_top_k,
                "checkpoint_save_last": self.trainer.checkpoint_save_last,
                "clear_me_every_step": True,
                "clear_me_between_losses": self.trainer.clear_sparse_state_between_losses,
                "cuda_empty_cache_interval": self.trainer.empty_cuda_cache_interval,
            },
            "ctm": {
                "teacher_name": self.teacher.name,
                "teacher_trajectory_dir": str(trajectory_dir),
                "trajectory_quality_path": str(quality) if quality else None,
                "base_cache_dir": str(base_cache) if base_cache else None,
                "geometry_sidecar_dir": str(geometry_sidecars) if geometry_sidecars else None,
                "geometry_sidecar_required": self.data.geometry_sidecar_required or any(
                    weight > 0
                    for weight in (
                        self.loss.keypoint_coverage_weight,
                        self.loss.edge_length_weight,
                        self.loss.corner_angle_weight,
                    )
                ),
                "state_sanitize_mode": self.data.state_sanitize_mode,
                "state_sanitize_radius": self.data.state_sanitize_radius,
                "state_sanitize_min_valid_particles": self.data.state_sanitize_min_valid_particles,
                "state_sanitize_required": self.data.state_sanitize_required,
                "use_state_mmap": self.data.use_state_mmap,
                "teacher_steps": self.sampler.teacher_steps,
                "train_timesteps": self.sampler.train_timesteps,
                "noise_schedule": self.sampler.noise_schedule,
                "beta_start": self.sampler.beta_start,
                "beta_end": self.sampler.beta_end,
                "diffusion_timesteps": self.sampler.diffusion_timesteps,
                "triplet_sampler": self.sampler.train,
                "validation_triplet_sampler": self.sampler.validation,
                "ctm_random_dt_max": self.sampler.random_dt_max,
                "ctm_random_dt_strategy": self.sampler.random_dt_strategy,
                "ctm_random_dt_weight_power": self.sampler.random_dt_weight_power,
                "ctm_random_s_strategy": self.sampler.random_s_strategy,
                "curriculum_alpha": self.sampler.curriculum_alpha,
                "curriculum_delta": self.sampler.curriculum_delta,
                "curriculum_rho": self.sampler.curriculum_rho,
                "curriculum_full_tau": self.sampler.curriculum_full_tau,
                "curriculum_tau_mode": self.sampler.curriculum_tau_mode,
                "curriculum_total_epochs": self.sampler.curriculum_total_epochs,
                "curriculum_total_samples": self.sampler.curriculum_total_samples,
                "curriculum_eta0": self.sampler.curriculum_eta0,
                "rollout_anchor_prob": self.sampler.rollout_anchor_probability,
                "teacher_dt_max": self.sampler.teacher_dt_max,
                "teacher_dt_weight_power": self.sampler.teacher_dt_weight_power,
                "validation_interval_gaps": self.sampler.validation_gaps,
                "validation_tdt_mode": self.sampler.validation_tdt_mode,
                "validation_repeat_first_frame": self.sampler.validation_repeat_first_frame,
                "validation_repeat_count": self.sampler.validation_repeat_count,
                "validation_t_idx": self.sampler.fixed_triplet[0] if self.sampler.fixed_triplet else None,
                "validation_tdt_idx": self.sampler.fixed_triplet[1] if self.sampler.fixed_triplet else None,
                "validation_s_idx": self.sampler.fixed_triplet[2] if self.sampler.fixed_triplet else None,
                "local_path_gaps": self.sampler.local_path_gaps,
                "deployment_path_probability": self.sampler.deployment_path_probability,
                "target_model": self.model.target_model,
                "target_ema_rate": self.model.target_ema_rate,
                "loss_target_mode": self.loss.target_mode,
                "sample_steps": self.eval.sample_steps,
                "eval_sample_steps": self.eval.compare_steps,
                "val_metric_sample_steps": self.eval.compare_steps,
                "eval_model_source": self.eval.model_source,
                "ckdtree_workers": self.loss.nearest_neighbor_workers,
                "drift_radius_path": str(drift_radius) if drift_radius else None,
                "drift_radius_margin": self.model.drift_radius_margin,
            },
            "loss": {
                "training_objective": self.loss.training_objective,
                "path_huber_beta": self.loss.path_huber_beta,
                "path_all_weight": self.loss.path_all_weight,
                "path_motion_weight": self.loss.path_motion_weight,
                "path_density_weight": self.loss.path_density_weight,
                "path_partial_distance_weight": self.loss.path_partial_distance_weight,
                "path_density_voxel_size": self.loss.path_density_voxel_size,
                "path_micro_weight": self.loss.path_micro_weight,
                "path_micro_direction_weight": self.loss.path_micro_direction_weight,
                "path_free_space_weight": self.loss.path_free_space_weight,
                "ctm_align_weight": self.loss.align_weight,
                "ctm_p2t_weight": self.loss.pred_to_teacher_weight,
                "ctm_t2p_weight": self.loss.teacher_to_pred_weight,
                "ctm_teacher_coverage_points": self.loss.teacher_coverage_points,
                "ctm_gt_cov_weight": self.loss.gt_coverage_weight,
                "teacher_anchor_align_weight": self.loss.teacher_anchor_align_weight,
                "teacher_anchor_p2t_weight": self.loss.teacher_anchor_pred_to_teacher_weight,
                "teacher_anchor_t2p_weight": self.loss.teacher_anchor_teacher_to_pred_weight,
                "teacher_direction_weight": self.loss.teacher_direction_weight,
                "teacher_magnitude_weight": self.loss.teacher_magnitude_weight,
                "teacher_min_displacement": self.loss.teacher_min_displacement,
                "teacher_direction_mode": self.loss.teacher_direction_mode,
                "teacher_direction_gate_scale": self.loss.teacher_direction_gate_scale,
                "teacher_fidelity_epochs": self.loss.teacher_fidelity_epochs,
                "gt_refine_ramp_epochs": self.loss.gt_refine_ramp_epochs,
                "gt_refine_schedule": self.loss.gt_refine_schedule,
                "gt_refine_max_scale": self.loss.gt_refine_max_scale,
                "gt_refine_mode": self.loss.gt_refine_mode,
                "gt_precision_weight": self.loss.gt_precision_weight,
                "gt_recall_weight": self.loss.gt_recall_weight,
                "gt_surface_weight": self.loss.gt_surface_weight,
                "gt_surface_thresholds": self.loss.gt_surface_thresholds,
                "gt_surface_threshold_weights": self.loss.gt_surface_threshold_weights,
                "gt_surface_temperature": self.loss.gt_surface_temperature,
                "gt_detail_weight": self.loss.gt_detail_weight,
                "gt_detail_f1_weight": self.loss.gt_detail_f1_weight,
                "gt_detail_anchor_weight": self.loss.gt_detail_anchor_weight,
                "gt_detail_tail_weight": self.loss.gt_detail_tail_weight,
                "gt_teacher_keep_radius": self.loss.gt_teacher_keep_radius,
                "gt_teacher_correction_clip": self.loss.gt_teacher_correction_clip,
                "gt_tail_clip": self.loss.gt_tail_clip,
                "gt_rollout_segment_mode": self.loss.gt_rollout_segment_mode,
                "gt_on_policy_anchor_weight": self.loss.gt_on_policy_anchor_weight,
                "voxel_sizes": self.loss.voxel_sizes,
                "voxel_scale_weights": self.loss.voxel_scale_weights,
                "voxel_dice_weight": self.loss.voxel_dice_weight,
                "occupied_count_weight": self.loss.occupied_count_weight,
                "density_collision_weight": self.loss.density_collision_weight,
                "sparse_support_weight": self.loss.sparse_support_weight,
                "sparse_support_focal_gamma": self.loss.sparse_support_focal_gamma,
                "sparse_support_density_margin": self.loss.sparse_support_density_margin,
                "sliced_ot_weight": self.loss.sliced_ot_weight,
                "sliced_ot_voxel_size": self.loss.sliced_ot_voxel_size,
                "sliced_ot_representative_points": self.loss.sliced_ot_representative_points,
                "sliced_ot_projection_directions": self.loss.sliced_ot_projection_directions,
                "keypoint_coverage_weight": self.loss.keypoint_coverage_weight,
                "keypoint_coverage_mode": self.loss.keypoint_coverage_mode,
                "keypoint_coverage_threshold": self.loss.keypoint_coverage_threshold,
                "keypoint_candidate_k": self.loss.keypoint_candidate_k,
                "remote_coverage_weight": self.loss.remote_coverage_weight,
                "remote_coverage_points": self.loss.remote_coverage_points,
                "remote_coverage_threshold": self.loss.remote_coverage_threshold,
                "remote_coverage_max_distance": self.loss.remote_coverage_max_distance,
                "remote_coverage_voxel_size": self.loss.remote_coverage_voxel_size,
                "edge_length_weight": self.loss.edge_length_weight,
                "corner_angle_weight": self.loss.corner_angle_weight,
                "ctm_gt_cov_full_cloud": True,
                "dsm_weight": self.loss.dsm_weight,
                "rollout_reentry_weight": self.loss.rollout_reentry_weight,
            },
            "model": {
                "out_dim": self.model.out_dim,
                "transition_parameterization": self.model.transition_parameterization,
                "ctm_unet_variant": self.model.variant,
                "ctm_attn_layers": self.model.attention_layers,
                "ctm_attn_heads": self.model.attention_heads,
                "ctm_attn_dim": self.model.attention_dim,
                "ctm_attn_min_k": self.model.attention_min_k,
                "ctm_attn_max_k": self.model.attention_max_k,
                "ctm_attn_use_local_closest": self.model.attention_use_local_closest,
                "ctm_attn_visibility_gate": self.model.attention_visibility_gate,
                "ctm_attn_visibility_ratio": self.model.attention_visibility_ratio,
                "ctm_attn_visibility_softness": self.model.attention_visibility_softness,
                "exact_candidate_k": self.model.exact_candidate_k,
                "exact_fine_k": self.model.exact_fine_k,
                "exact_hidden_dim": self.model.exact_hidden_dim,
                "exact_pair_dim": self.model.exact_pair_dim,
                "exact_step_limit": self.model.exact_step_limit,
                "exact_fine_limit": self.model.exact_fine_limit,
                "exact_ray_height": self.model.exact_ray_height,
                "exact_ray_width": self.model.exact_ray_width,
                "exact_ray_fov_up": self.model.exact_ray_fov_up,
                "exact_ray_fov_down": self.model.exact_ray_fov_down,
                "exact_ray_surface_margin": self.model.exact_ray_surface_margin,
                "exact_ray_softness": self.model.exact_ray_softness,
            },
        }


GROUP_TYPES = {
    "paths": PathsConfig,
    "teacher": TeacherConfig,
    "data": DataConfig,
    "model": ModelConfig,
    "sampler": SamplerConfig,
    "loss": LossConfig,
    "trainer": TrainerConfig,
    "eval": EvalConfig,
}


def _build_group(group_type: Type[T], raw: Any, name: str) -> T:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise TypeError("%s must be a mapping" % name)
    allowed = {item.name for item in fields(group_type)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError("Unknown %s config keys: %s" % (name, ", ".join(sorted(unknown))))
    return group_type(**raw)


def apply_override(raw: Dict[str, Any], expression: str) -> None:
    if "=" not in expression:
        raise ValueError("Override must use dotted.path=value: %s" % expression)
    dotted, value_text = expression.split("=", 1)
    parts = [part for part in dotted.split(".") if part]
    if not parts:
        raise ValueError("Override path is empty")
    cursor: Dict[str, Any] = raw
    for part in parts[:-1]:
        existing = cursor.get(part)
        if existing is None:
            existing = {}
            cursor[part] = existing
        if not isinstance(existing, dict):
            raise ValueError("Override traverses a scalar at %s" % part)
        cursor = existing
    cursor[parts[-1]] = yaml.safe_load(value_text)


def config_from_dict(raw: Dict[str, Any], overrides: Optional[List[str]] = None) -> ProjectConfig:
    if not isinstance(raw, dict):
        raise TypeError("Top-level config must be a mapping")
    raw = dict(raw)
    for expression in overrides or []:
        apply_override(raw, expression)
    loss_raw = raw.get("loss")
    if isinstance(loss_raw, dict):
        loss_raw = dict(loss_raw)
        for legacy_key in ("center_weight", "center_alpha", "center_sigma_m"):
            if legacy_key in loss_raw:
                warnings.warn(
                    "loss.%s is deprecated and ignored; center weighting was removed" % legacy_key,
                    DeprecationWarning,
                    stacklevel=2,
                )
                loss_raw.pop(legacy_key)
        raw["loss"] = loss_raw
    allowed = {"experiment"} | set(GROUP_TYPES)
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError("Unknown top-level config keys: %s" % ", ".join(sorted(unknown)))
    kwargs: Dict[str, Any] = {"experiment": str(raw.get("experiment", "trajsculpt_ctm"))}
    for name, group_type in GROUP_TYPES.items():
        kwargs[name] = _build_group(group_type, raw.get(name), name)
    return ProjectConfig(**kwargs)


def load_config(path: str, overrides: Optional[List[str]] = None) -> ProjectConfig:
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return config_from_dict(raw, overrides)


def create_run_dir(config: ProjectConfig) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return config.path(config.paths.runs) / config.experiment / stamp


def write_run_manifest(config: ProjectConfig, run_dir: Path, argv: Optional[List[str]] = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False),
        encoding="utf-8",
    )
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = "uncommitted"
    metadata = {
        "argv": list(argv or sys.argv),
        "git_commit": commit,
        "python": sys.version,
        "seed": config.trainer.seed,
    }
    try:
        import torch
        import lightning
        import pytorch_lightning

        metadata.update(
            {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "lightning": lightning.__version__,
                "pytorch_lightning": pytorch_lightning.__version__,
            }
        )
    except Exception as exc:
        metadata["environment_error"] = repr(exc)
    (run_dir / "run.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
