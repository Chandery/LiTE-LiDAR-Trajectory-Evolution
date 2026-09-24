from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from pykeops.torch import LazyTensor
from lightning.pytorch import LightningModule
from torch.optim.lr_scheduler import LambdaLR

from trajsculpt.compat import ensure_lidiff_on_path
from trajsculpt.config import ProjectConfig
from trajsculpt.data.trajectories import (
    load_ctm_final_raw,
    load_ctm_states_and_timesteps,
    resolve_sanitize_radius,
)
from trajsculpt.data.samplers import rollout_state_schedule
from trajsculpt.models.ctm import CTMOutput, LiDiffNoiseSchedule
from trajsculpt.models.sparse_ctm import (
    MinkGlobalEncMultiScale,
    MinkUNetDiffCTM,
    MinkUNetDiffCTMAttn,
    MinkUNetDiffCTMExact,
)
from trajsculpt.runtime.metrics import (
    DEFAULT_IOU_VOXEL_SIZES,
    chamfer_distance,
    directional_distance_statistics,
    geometry_statistics,
    voxel_distribution_statistics,
    voxel_occupancy_stats,
    voxel_size_label,
)
from trajsculpt.runtime.rollout import rollout, timestep_for_state, trajectory_schedule
from trajsculpt.runtime.sparse import SparseRuntime
from trajsculpt.training.objectives import (
    CTMObjective,
    DirectPathBreakdown,
    GTRefinementBreakdown,
    LossBreakdown,
    gt_coverage_loss,
    gt_refinement_loss,
    symmetric_nearest_smooth_l1,
    direct_path_loss,
    teacher_fidelity_loss,
)
from trajsculpt.training.detail_geometry import sparse_support_calibration_loss

ensure_lidiff_on_path()

import MinkowskiEngine as ME
import lidiff.models.minkunet as lidiff_minknet
from lidiff.utils.collations import feats_to_coord


def load_radius_table(path: Optional[str]) -> Dict[int, float]:
    if not path or not Path(path).is_file():
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    records = payload.get("gaps", payload)
    result = {}
    for gap, value in records.items():
        radius = value.get("radius") if isinstance(value, dict) else value
        if radius is not None:
            result[int(gap)] = float(radius)
    return result


def delta_statistics(prediction: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
    pred = prediction.detach()
    ref = target.detach()
    pred_norm = torch.linalg.vector_norm(pred, dim=-1)
    ref_norm = torch.linalg.vector_norm(ref, dim=-1)
    dot = (pred * ref).sum(dim=-1)
    return {
        "delta_pred_norm": pred_norm.mean(),
        "delta_target_norm": ref_norm.mean(),
        "delta_norm_ratio": pred_norm.mean() / ref_norm.mean().clamp_min(1e-6),
        "delta_cosine": (dot / (pred_norm * ref_norm).clamp_min(1e-6)).mean(),
        "delta_projection_ratio": (dot / ref_norm.square().clamp_min(1e-6)).mean(),
    }


def output_gradient_norm(loss: torch.Tensor, output: Optional[torch.Tensor]) -> torch.Tensor:
    """Measure each objective's effective signal without another network backward."""
    if output is None or not loss.requires_grad:
        return loss.new_zeros(())
    gradient = torch.autograd.grad(
        loss,
        output,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if gradient is None:
        return loss.new_zeros(())
    return torch.linalg.vector_norm(gradient.detach())


def validation_rollout_sources(
    model_source: str,
    compare_student_during_validation: bool,
) -> list[tuple[str, Optional[str]]]:
    sources = [(model_source, None)]
    if model_source == "target" and compare_student_during_validation:
        sources.append(("student", "student"))
    return sources


def teacher_gt_chamfer(
    teacher: np.ndarray,
    ground_truth: np.ndarray,
    max_range: float,
    workers: int,
) -> float:
    return chamfer_distance(teacher, ground_truth, max_range, workers)


def exact_cached_schedule(
    table: torch.Tensor,
    t_index: torch.Tensor,
    s_index: torch.Tensor,
    explicit_start: Optional[torch.Tensor] = None,
    explicit_end: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract exact inclusive state schedules from the cached 51-state table."""
    starts = []
    ends = []
    for index in range(t_index.shape[0]):
        if int(t_index[index].item()) == int(s_index[index].item()):
            # Identity DSM boundaries do not need to correspond to one of the
            # cached teacher timestamps.  Their recurrent interval is empty.
            starts.append(0)
            ends.append(0)
            continue
        start = int(explicit_start[index].item()) if explicit_start is not None else -1
        end = int(explicit_end[index].item()) if explicit_end is not None else -1
        explicit_valid = (
            0 <= start <= end < table.shape[1]
            and int(table[index, start].item()) == int(t_index[index].item())
            and int(table[index, end].item()) == int(s_index[index].item())
        )
        if not explicit_valid:
            start_matches = torch.nonzero(
                table[index] == t_index[index], as_tuple=False
            ).flatten()
            end_matches = torch.nonzero(
                table[index] == s_index[index], as_tuple=False
            ).flatten()
            pairs = [
                (int(a.item()), int(b.item()))
                for a in start_matches
                for b in end_matches
                if int(a.item()) <= int(b.item())
            ]
            if not pairs:
                raise ValueError(
                    "Cannot map diffusion endpoints %d->%d to cached teacher states"
                    % (int(t_index[index].item()), int(s_index[index].item()))
                )
            start, end = min(pairs, key=lambda pair: pair[1] - pair[0])
        starts.append(start)
        ends.append(end)
    lengths = torch.tensor(
        [end - start for start, end in zip(starts, ends)],
        dtype=torch.long,
        device=table.device,
    )
    maximum = int(lengths.max().item()) if lengths.numel() else 0
    schedule = table.new_zeros((table.shape[0], maximum + 1))
    for index, (start, end) in enumerate(zip(starts, ends)):
        local = table[index, start : end + 1]
        schedule[index, : local.numel()] = local
        if local.numel() < maximum + 1:
            schedule[index, local.numel() :] = local[-1]
    return schedule, lengths


class CTMDistillationModule(LightningModule):
    """CTM orchestration; model, objective, rollout, metrics, and runtime are separate modules."""

    def __init__(self, config: ProjectConfig):
        super().__init__()
        self.config = config
        self.legacy = config.to_legacy_dict()
        self.save_hyperparameters({"config": config.to_dict()})
        self.automatic_optimization = False
        self.objective = CTMObjective(config.loss)
        self.noise_schedule = LiDiffNoiseSchedule(
            timesteps=config.sampler.diffusion_timesteps,
            beta_start=config.sampler.beta_start,
            beta_end=config.sampler.beta_end,
            schedule=config.sampler.noise_schedule,
        )
        self._validation_sums: Dict[str, torch.Tensor] = {}
        self._validation_counts: Dict[str, torch.Tensor] = {}
        self._validation_started_at = 0.0
        self._validation_max_frame_seconds = 0.0
        self._validation_frame_count = 0
        self._validation_raw_totals: Dict[str, torch.Tensor] = {}
        self._validation_diagnostics: Dict[str, list[torch.Tensor]] = {}
        self._capture_sparse_diagnostics = False
        self._last_path_aux = None
        self.sparse_runtime = SparseRuntime(config.trainer.empty_cuda_cache_interval)
        self.radius_table = load_radius_table(self.legacy["ctm"]["drift_radius_path"])

        kwargs = {
            "in_channels": 3,
            "out_channels": config.model.out_dim,
            "match_distance_scale": config.data.resolution,
        }
        if config.model.variant in {"radius_attn", "exact_path_recurrent"}:
            kwargs.update(
                {
                    "attn_layers": config.model.attention_layers,
                    "attn_heads": config.model.attention_heads,
                    "attn_dim": config.model.attention_dim,
                    "attn_min_k": config.model.attention_min_k,
                    "attn_max_k": config.model.attention_max_k,
                    "attn_use_local_closest": config.model.attention_use_local_closest,
                    "attn_visibility_gate": config.model.attention_visibility_gate,
                    "attn_visibility_ratio": config.model.attention_visibility_ratio,
                    "attn_visibility_softness": config.model.attention_visibility_softness,
                }
            )
            if config.model.variant == "exact_path_recurrent":
                kwargs.update(
                    {
                        "exact_candidate_k": config.model.exact_candidate_k,
                        "exact_fine_k": config.model.exact_fine_k,
                        "exact_hidden_dim": config.model.exact_hidden_dim,
                        "exact_pair_dim": config.model.exact_pair_dim,
                        "exact_step_limit": config.model.exact_step_limit,
                        "exact_fine_limit": config.model.exact_fine_limit,
                        "exact_ray_height": config.model.exact_ray_height,
                        "exact_ray_width": config.model.exact_ray_width,
                        "exact_ray_fov_up": config.model.exact_ray_fov_up,
                        "exact_ray_fov_down": config.model.exact_ray_fov_down,
                        "exact_ray_surface_margin": config.model.exact_ray_surface_margin,
                        "exact_ray_softness": config.model.exact_ray_softness,
                        "exact_enable_fine": config.model.exact_enable_fine,
                        "exact_enable_router": config.model.exact_enable_router,
                        "exact_use_static_nn": config.model.exact_use_static_nn,
                    }
                )
            self.partial_encoder = MinkGlobalEncMultiScale(in_channels=3, out_channels=config.model.out_dim)
            network_class = (
                MinkUNetDiffCTMExact
                if config.model.variant == "exact_path_recurrent"
                else MinkUNetDiffCTMAttn
            )
            self.student = network_class(**kwargs, record_match_distance=False)
            target_encoder_factory = lambda: MinkGlobalEncMultiScale(
                in_channels=3,
                out_channels=config.model.out_dim,
            )
            target_student_factory = lambda: network_class(
                **kwargs,
                record_match_distance=False,
            )
        else:
            self.partial_encoder = lidiff_minknet.MinkGlobalEnc(in_channels=3, out_channels=config.model.out_dim)
            self.student = MinkUNetDiffCTM(**kwargs, record_match_distance=False)
            target_encoder_factory = lambda: lidiff_minknet.MinkGlobalEnc(
                in_channels=3,
                out_channels=config.model.out_dim,
            )
            target_student_factory = lambda: MinkUNetDiffCTM(**kwargs, record_match_distance=False)

        self.target_partial_encoder = None
        self.target_student = None
        if config.model.target_model:
            # MinkowskiEngine modules carry C++ state that is not deepcopy-safe.
            # Recreate the modules and copy only the state, matching the original
            # LiDF target-network construction.
            self.target_partial_encoder = target_encoder_factory()
            self.target_student = target_student_factory()
            self.target_partial_encoder.load_state_dict(self.partial_encoder.state_dict())
            self.target_student.load_state_dict(self.student.state_dict())
            self._freeze_target()
        self.sparse_runtime.track_diagnostics(self.student, self.target_student)
        self._record_initial_validation = False
        self._initial_student_target_parameter_diff = None

    def _freeze_target(self) -> None:
        for module in (self.target_partial_encoder, self.target_student):
            if module is not None:
                module.requires_grad_(False)
                module.eval()

    @torch.no_grad()
    def copy_student_to_target(self) -> None:
        """Initialize an EMA target from a checkpoint that predates target_model."""
        if self.target_student is None or self.target_partial_encoder is None:
            return
        self.target_partial_encoder.load_state_dict(self.partial_encoder.state_dict())
        self.target_student.load_state_dict(self.student.state_dict())
        self._freeze_target()

    def train(self, mode: bool = True):
        super().train(mode)
        self._freeze_target()
        return self

    @torch.no_grad()
    def update_target_ema(self) -> None:
        if self.target_student is None or self.target_partial_encoder is None:
            return
        rate = self.config.model.target_ema_rate
        for target, source in (
            (self.target_partial_encoder, self.partial_encoder),
            (self.target_student, self.student),
        ):
            for target_parameter, source_parameter in zip(target.parameters(), source.parameters()):
                target_parameter.mul_(rate).add_(source_parameter, alpha=1.0 - rate)
            for target_buffer, source_buffer in zip(target.buffers(), source.buffers()):
                if target_buffer.dtype.is_floating_point:
                    target_buffer.mul_(rate).add_(source_buffer, alpha=1.0 - rate)
                else:
                    target_buffer.copy_(source_buffer)

    def points_to_tensor(
        self,
        points: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        features: Optional[torch.Tensor] = None,
    ):
        coordinates = ME.utils.batched_coordinates(list(points[:]), dtype=torch.float32, device=self.device)
        quantized = coordinates.clone()
        quantized[:, 1:] = feats_to_coord(coordinates[:, 1:], self.config.data.resolution, mean, std)
        if features is None:
            sparse_features = coordinates[:, 1:]
        else:
            sparse_features = ME.utils.batched_coordinates(
                list(features[:]),
                dtype=torch.float32,
                device=self.device,
            )[:, 1:]
        return ME.TensorField(
            features=sparse_features,
            coordinates=quantized,
            quantization_mode=ME.SparseTensorQuantizationMode.UNWEIGHTED_AVERAGE,
            minkowski_algorithm=ME.MinkowskiAlgorithm.SPEED_OPTIMIZED,
            device=self.device,
        )

    def diffusion_state_gap(
        self,
        t_index: torch.Tensor,
        s_index: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[object]]:
        path_aux = None
        scale = self.config.sampler.teacher_steps / max(float(self.config.sampler.train_timesteps - 1), 1.0)
        return torch.round((t_index.float() - s_index.float()).clamp_min(0.0) * scale).long().clamp(
            min=0,
            max=self.config.sampler.teacher_steps,
        )

    def batch_state_gap(self, batch: dict, start_key: str, end_key: str) -> torch.Tensor:
        gap = batch[end_key].to(self.device).long() - batch[start_key].to(self.device).long()
        if bool((gap < 0).any()):
            raise ValueError("Cached CTM state indices must be monotone")
        return gap.clamp(min=0, max=self.config.sampler.teacher_steps)

    def radius_for_gap(self, gaps: torch.Tensor) -> torch.Tensor:
        values = gaps.detach().cpu().numpy().astype(np.float32)
        if self.radius_table:
            known = np.asarray(sorted(self.radius_table), dtype=np.float32)
            radii = np.asarray([self.radius_table[int(gap)] for gap in known], dtype=np.float32)
            result = np.interp(values, known, radii)
        else:
            result = values * 0.5 + self.config.model.drift_radius_margin
        return torch.as_tensor(result, dtype=torch.float32, device=self.device)

    def exact_micro_schedule(
        self,
        batch: dict,
        t_index: torch.Tensor,
        s_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve exact cached state intervals; never infer them from timestep distance."""
        # DSM is defined at the identity boundary t == s.  It has no cached
        # teacher interval and therefore no recurrent micro transitions.
        if bool(torch.all(t_index == s_index)):
            return (
                t_index.new_zeros((t_index.shape[0], 1)),
                t_index.new_zeros((t_index.shape[0],)),
            )
        if "trajectory_state_timesteps" not in batch:
            raise ValueError("exact recurrent matching requires trajectory_state_timesteps")
        table = batch["trajectory_state_timesteps"].to(self.device).long()
        explicit_start = batch.get("state_t_idx")
        explicit_end = batch.get("state_s_idx")
        if explicit_start is not None:
            explicit_start = explicit_start.to(self.device).long()
            explicit_end = explicit_end.to(self.device).long()
        return exact_cached_schedule(
            table, t_index, s_index, explicit_start, explicit_end
        )

    def _network_forward(
        self,
        points: torch.Tensor,
        t_index: torch.Tensor,
        s_index: torch.Tensor,
        batch: dict,
        state_gap: torch.Tensor,
        partial_encoder,
        network,
    ) -> torch.Tensor:
        path_aux = None
        point_field = self.points_to_tensor(points, batch["mean"], batch["std"])
        condition_field = self.points_to_tensor(batch["pcd_part"], batch["mean"], batch["std"])
        condition = partial_encoder(condition_field)
        if self.config.model.variant == "radius_attn":
            radius = self.radius_for_gap(state_gap)
            output = network(
                point_field,
                point_field.sparse(),
                condition,
                t_index,
                s_index,
                radius=radius,
            )
        elif self.config.model.variant == "exact_path_recurrent":
            micro_timesteps, micro_lengths = self.exact_micro_schedule(
                batch, t_index, s_index
            )
            output, path_aux = network(
                point_field,
                point_field.sparse(),
                condition,
                t_index,
                s_index,
                micro_timesteps=micro_timesteps,
                micro_lengths=micro_lengths,
                raw_partial=batch["pcd_part"].to(self.device),
                mean=batch["mean"].to(self.device),
                std=batch["std"].to(self.device),
                return_aux=True,
            )
        else:
            output = network(point_field, point_field.sparse(), condition, t_index, s_index)
        if self._capture_sparse_diagnostics:
            self._snapshot_sparse_diagnostics(network)
        return output.reshape(t_index.shape[0], -1, 3), path_aux

    def _snapshot_sparse_diagnostics(self, network) -> None:
        for family, attribute in (
            ("attention", "last_attention_stats"),
            ("match", "last_match_distance_stats"),
        ):
            for layer, values in getattr(network, attribute, {}).items():
                for name, value in values.items():
                    key = "val/diagnostics/%s/%s/%s" % (family, layer, name)
                    tensor = torch.as_tensor(value).detach().float().cpu()
                    self._validation_diagnostics.setdefault(key, []).append(tensor)

    def ctm_forward(
        self,
        points: torch.Tensor,
        t_index: torch.Tensor,
        s_index: torch.Tensor,
        batch: dict,
        model_source: str = "student",
        state_gap: Optional[torch.Tensor] = None,
    ) -> CTMOutput:
        if state_gap is None:
            state_gap = self.diffusion_state_gap(t_index, s_index)
        if model_source == "student":
            partial_encoder = self.partial_encoder
            network = self.student
        elif model_source == "target":
            if self.target_student is None or self.target_partial_encoder is None:
                raise RuntimeError("model_source=target requires model.target_model=true")
            partial_encoder = self.target_partial_encoder
            network = self.target_student
        else:
            raise ValueError("model_source must be student or target")
        raw_delta, path_aux = self._network_forward(
            points,
            t_index,
            s_index,
            batch,
            state_gap,
            partial_encoder,
            network,
        )
        if self.config.model.transition_parameterization == "direct_displacement":
            denoised = points + raw_delta
            return CTMOutput(
                raw_delta=raw_delta,
                denoised=denoised,
                transition=denoised,
                transition_delta=raw_delta,
                path_aux=path_aux,
            )
        result = self.noise_schedule.parameterize(points, raw_delta, t_index, s_index)
        result.path_aux = path_aux
        return result

    def forward(
        self,
        points: torch.Tensor,
        t_index: torch.Tensor,
        s_index: torch.Tensor,
        batch: dict,
        state_gap: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ctm_forward(
            points,
            t_index,
            s_index,
            batch,
            model_source="student",
            state_gap=state_gap,
        ).transition_delta

    def target_forward(
        self,
        points: torch.Tensor,
        t_index: torch.Tensor,
        s_index: torch.Tensor,
        batch: dict,
        state_gap: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ctm_forward(
            points,
            t_index,
            s_index,
            batch,
            model_source="target",
            state_gap=state_gap,
        ).transition_delta

    def direct_path_source(self, batch: dict) -> torch.Tensor:
        """Build the source for D0/D1 or an on-policy D2 prefix."""
        source = batch["x_t"].to(self.device)
        sampler_names = tuple(str(value) for value in batch.get("sampler_name", ()))
        if not sampler_names or not all(name == "direct_on_policy" for name in sampler_names):
            return source
        starts = batch["state_t_idx"].to(self.device).long()
        rollout_start = batch["rollout_start"].to(self.device)
        rollout_timesteps = batch["rollout_timesteps"].to(self.device).long()
        deployment_states = rollout_state_schedule(self.config.sampler.teacher_steps, 4)
        values = []
        for index in range(source.shape[0]):
            value = rollout_start[index : index + 1]
            try:
                segment = deployment_states.index(int(starts[index].item()))
            except ValueError as error:
                raise ValueError(
                    "D2 source state is not a deployment anchor: %s" % starts[index].item()
                ) from error
            subset = self.subset_batch(batch, torch.tensor([index], device=self.device))
            with torch.no_grad():
                for prefix_index in range(segment):
                    t_value = rollout_timesteps[index : index + 1, prefix_index]
                    s_value = rollout_timesteps[index : index + 1, prefix_index + 1]
                    value = value + self.forward(value, t_value, s_value, subset)
            values.append(value)
        return torch.cat(values, dim=0)

    def direct_path_outputs(self, batch: dict, model_source: str = "student"):
        if model_source == "student":
            source = self.direct_path_source(batch)
        elif model_source == "target":
            if self.target_student is None or self.target_partial_encoder is None:
                raise RuntimeError("model_source=target requires model.target_model=true")
            source = batch["x_t"].to(self.device)
        else:
            raise ValueError("model_source must be student or target")
        t_index = batch["t_index"].to(self.device)
        s_index = batch["s_index"].to(self.device)
        state_gap = self.batch_state_gap(batch, "state_t_idx", "state_s_idx")
        output = self.ctm_forward(
            source,
            t_index,
            s_index,
            batch,
            model_source=model_source,
            state_gap=state_gap,
        )
        prediction = source + output.transition_delta
        target = batch["x_s_teacher"].to(self.device)
        micro_position = prediction.new_zeros(())
        micro_direction = prediction.new_zeros(())
        free_space = prediction.new_zeros(())
        if model_source == "student" and self.config.model.variant == "exact_path_recurrent":
            micro_position, micro_direction, free_space = self.exact_micro_losses(
                source, batch, aux=output.path_aux
            )
        gt_term = prediction.new_zeros(())
        configured_gt_scale = self.config.loss.direct_gt_scale_override
        gt_scale = (
            self.gt_refine_scale()
            if configured_gt_scale is None
            else float(configured_gt_scale)
        )
        terminal_mask = (
            batch["state_s_idx"].to(self.device).long()
            == int(self.config.sampler.teacher_steps)
        )
        if gt_scale > 0.0 and bool(terminal_mask.any()):
            terminal_geometry = None
            if batch.get("geometry") is not None:
                terminal_geometry = {
                    name: value.to(self.device)[terminal_mask]
                    for name, value in batch["geometry"].items()
                }
            gt_breakdown = gt_refinement_loss(
                prediction[terminal_mask],
                batch["pcd_full"].to(self.device)[terminal_mask],
                self.config.loss,
                teacher=target[terminal_mask],
                geometry=terminal_geometry,
                max_range=self.config.data.max_range,
            )
            gt_term = float(gt_scale) * gt_breakdown.total
        breakdown = direct_path_loss(
            source,
            prediction,
            target,
            batch["pcd_part"].to(self.device),
            self.config.loss,
            micro_position=micro_position,
            micro_direction=micro_direction,
            free_space=free_space,
            gt_refinement=gt_term,
        )
        return breakdown, source, prediction, target

    def exact_micro_losses(
        self, source: torch.Tensor, batch: dict, aux=None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lift the shared x3 path to fixed particle identities and supervise every micro step."""
        aux = self._last_path_aux if aux is None else aux
        if aux is None:
            raise RuntimeError("exact recurrent model did not return path diagnostics")
        teacher = batch["micro_teacher_states"].to(self.device)
        lengths = batch["micro_lengths"].to(self.device).long()
        position_terms = []
        direction_terms = []
        free_terms = []
        for batch_index in range(source.shape[0]):
            query_index = torch.nonzero(
                aux.query_batch == batch_index, as_tuple=False
            ).flatten()
            length = int(lengths[batch_index].item())
            if query_index.numel() == 0 or length == 0:
                continue
            source_points = source[batch_index]
            initial = aux.initial_positions[query_index]
            source_lazy = LazyTensor(source_points[:, None, :])
            query_lazy = LazyTensor(initial[None, :, :])
            nearest = ((source_lazy - query_lazy) ** 2).sum(-1).argmin(dim=1).view(-1)
            query_path = aux.micro_positions[query_index, :length]
            lifted = source_points[:, None, :] + (
                query_path[nearest] - initial[nearest, None, :]
            )
            teacher_path = teacher[batch_index, 1 : length + 1].transpose(0, 1)
            position_terms.append(
                F.smooth_l1_loss(
                    lifted,
                    teacher_path.detach(),
                    beta=float(self.config.loss.path_huber_beta),
                )
            )
            predicted_previous = torch.cat(
                (source_points[:, None, :], lifted[:, :-1]), dim=1
            )
            teacher_previous = teacher[batch_index, :length].transpose(0, 1)
            predicted_step = lifted - predicted_previous
            teacher_step = teacher_path.detach() - teacher_previous.detach()
            moving = torch.linalg.vector_norm(teacher_step, dim=-1) >= 0.02
            if bool(moving.any()):
                direction_terms.append(
                    (1.0 - F.cosine_similarity(
                        predicted_step[moving], teacher_step[moving], dim=-1
                    )).mean()
                )
            router = aux.router_weights[query_index, :length][nearest]
            radial = predicted_previous / torch.linalg.vector_norm(
                predicted_previous, dim=-1, keepdim=True
            ).clamp_min(1e-6)
            inward = F.relu(-(predicted_step * radial).sum(dim=-1))
            free_weight = router[..., 1].detach()
            if bool((free_weight > 0).any()):
                free_terms.append(
                    (inward * free_weight).sum() / free_weight.sum().clamp_min(1e-6)
                )
        zero = source.new_zeros(())
        position_loss = torch.stack(position_terms).mean() if position_terms else zero
        direction_loss = torch.stack(direction_terms).mean() if direction_terms else zero
        free_loss = torch.stack(free_terms).mean() if free_terms else zero
        return position_loss, direction_loss, free_loss

    def direct_path_training_step(self, batch: dict, batch_index: int):
        optimizer = self.optimizers()
        optimizer.zero_grad(set_to_none=True)
        breakdown, source, prediction, target = self.direct_path_outputs(batch)
        batch_size = int(source.shape[0])
        zero = prediction.new_zeros(())
        if not self._all_ranks_finite(breakdown.total, prediction):
            return self._reject_nonfinite_update(optimizer, 1, batch_size, zero)
        self.manual_backward(breakdown.total)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in self.parameters() if parameter.requires_grad],
            max_norm=self.config.trainer.gradient_clip_norm,
        )
        if not self._all_ranks_finite(grad_norm):
            return self._reject_nonfinite_update(optimizer, 2, batch_size, zero)
        optimizer.step()
        self.update_target_ema()
        values = breakdown.detached_scalars()
        self.log("train/loss", values["total"], prog_bar=True, on_step=True, on_epoch=True, batch_size=batch_size)
        for name, value in values.items():
            self.log("train/loss_path_%s" % name, value, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/path_move_ratio", (torch.linalg.vector_norm(prediction - source, dim=-1).mean() / torch.linalg.vector_norm(target - source, dim=-1).mean().clamp_min(1e-6)).detach(), on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/path_cosine", F.cosine_similarity((prediction - source).flatten(0, 1), (target - source).flatten(0, 1), dim=-1).mean().detach(), on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/grad_norm", grad_norm.detach(), on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/update_applied", 1.0, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/skipped_nonfinite", 0.0, on_step=True, on_epoch=True, batch_size=batch_size)
        self.sparse_runtime.cleanup(int(self.global_step))
        return values["total"]

    def subset_batch(self, batch: dict, mask: torch.Tensor) -> dict:
        result = {
            "pcd_part": batch["pcd_part"].to(self.device)[mask],
            "mean": batch["mean"].to(self.device)[mask],
            "std": batch["std"].to(self.device)[mask],
        }
        for key in (
            "trajectory_state_timesteps",
            "state_t_idx",
            "state_s_idx",
            "micro_teacher_states",
            "micro_lengths",
        ):
            if key in batch:
                result[key] = batch[key].to(self.device)[mask]
        return result


    def compute_ctm_outputs(
        self, batch: dict, return_path_aux: bool = False
    ):
        source = batch["x_t"].to(self.device)
        x_tdt = batch["x_tdt"].to(self.device)
        t_index = batch["t_index"].to(self.device)
        tdt_index = batch["tdt_index"].to(self.device)
        s_index = batch["s_index"].to(self.device)
        if bool((t_index < tdt_index).any()) or bool((tdt_index < s_index).any()):
            raise ValueError("CTM triplets require t >= tdt >= s in diffusion time")

        terminal = torch.zeros_like(s_index)
        outer_gap = (
            self.config.sampler.teacher_steps - batch["state_s_idx"].to(self.device).long()
        ).clamp(min=0, max=self.config.sampler.teacher_steps)

        # Build the detached target before the differentiable estimate. Once
        # materialized as a dense tensor, its sparse coordinate maps and CUDA
        # cache are no longer needed. Clearing them here prevents two target-
        # only sparse forwards from overlapping the estimate backward graph.
        with torch.no_grad():
            inner_target = self.ctm_forward(
                x_tdt,
                tdt_index,
                s_index,
                batch,
                model_source="student",
                state_gap=self.batch_state_gap(batch, "state_tdt_idx", "state_s_idx"),
            ).transition
            target = self.ctm_forward(
                inner_target,
                s_index,
                terminal,
                batch,
                model_source="target",
                state_gap=outer_gap,
            ).transition.detach()
        self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)

        inner_estimate_output = self.ctm_forward(
            source,
            t_index,
            s_index,
            batch,
            model_source="student",
            state_gap=self.batch_state_gap(batch, "state_t_idx", "state_s_idx"),
        )
        inner_estimate = inner_estimate_output.transition
        estimate = self.ctm_forward(
            inner_estimate,
            s_index,
            terminal,
            batch,
            model_source="target",
            state_gap=outer_gap,
        ).transition

        base_mask = batch["state_tdt_idx"].to(self.device) == batch["state_s_idx"].to(self.device)
        base_count = int(base_mask.sum())
        non_base_count = int((~base_mask).sum())
        breakdown = self.objective(source, estimate, target)
        result = (breakdown, estimate, inner_estimate, base_count, non_base_count)
        if return_path_aux:
            return result + (inner_estimate_output.path_aux,)
        return result

    def compute_triplet_consistency_outputs(self, batch: dict):
        """One online triplet map against a detached EMA map, with no outer composition.

        The exact recurrent matcher expands every cached teacher transition into
        its micro steps.  Applying the legacy differentiable ``s -> 0`` outer
        map therefore creates a 37--50 step EMA input-Jacobian even when the
        sampled triplet itself is short.  Triplet consistency keeps the CTM
        ``(t, t+dt, s)`` contract while supervising only

            student(x_t, t -> s) == stopgrad(target(x_tdt, t+dt -> s)).

        Cached-teacher fidelity and exact micro-path losses are added by
        ``training_step`` exactly as in the controlled legacy experiment.
        """
        source = batch["x_t"].to(self.device)
        x_tdt = batch["x_tdt"].to(self.device)
        t_index = batch["t_index"].to(self.device)
        tdt_index = batch["tdt_index"].to(self.device)
        s_index = batch["s_index"].to(self.device)
        if bool((t_index < tdt_index).any()) or bool((tdt_index < s_index).any()):
            raise ValueError("CTM triplets require t >= tdt >= s in diffusion time")

        with torch.no_grad():
            target = self.ctm_forward(
                x_tdt,
                tdt_index,
                s_index,
                batch,
                model_source="target",
                state_gap=self.batch_state_gap(batch, "state_tdt_idx", "state_s_idx"),
            ).transition.detach()
        self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)

        online_output = self.ctm_forward(
            source,
            t_index,
            s_index,
            batch,
            model_source="student",
            state_gap=self.batch_state_gap(batch, "state_t_idx", "state_s_idx"),
        )
        prediction = online_output.transition
        breakdown = self.objective(source, prediction, target)
        base_mask = batch["state_tdt_idx"].to(self.device) == batch["state_s_idx"].to(self.device)
        return (
            breakdown,
            prediction,
            prediction,
            int(base_mask.sum()),
            int((~base_mask).sum()),
            online_output.path_aux,
        )

    def compute_exact_ctm_vjp(self, batch: dict):
        """Evaluate the frozen CTM outer map separately and return its input VJP.

        Exact recurrent matching over 180k points makes both the online sparse
        graph and the differentiable frozen-target sparse graph large.  Holding
        them simultaneously is unnecessary: because the EMA parameters are
        frozen, the exact student gradient is the target-map VJP multiplied by
        the student's Jacobian.  This method computes that VJP first; the
        caller then recomputes only the student graph and applies it through a
        zero-valued surrogate with the same derivative.
        """
        source = batch["x_t"].to(self.device)
        x_tdt = batch["x_tdt"].to(self.device)
        t_index = batch["t_index"].to(self.device)
        tdt_index = batch["tdt_index"].to(self.device)
        s_index = batch["s_index"].to(self.device)
        if bool((t_index < tdt_index).any()) or bool((tdt_index < s_index).any()):
            raise ValueError("CTM triplets require t >= tdt >= s in diffusion time")

        terminal = torch.zeros_like(s_index)
        outer_gap = (
            self.config.sampler.teacher_steps - batch["state_s_idx"].to(self.device).long()
        ).clamp(min=0, max=self.config.sampler.teacher_steps)

        memory_debug = os.environ.get("TRAJSCULPT_MEMORY_DEBUG") == "1"
        if memory_debug:
            torch.cuda.reset_peak_memory_stats(self.device)
            _, direct_lengths = self.exact_micro_schedule(batch, t_index, s_index)
            _, midpoint_lengths = self.exact_micro_schedule(batch, tdt_index, s_index)
            _, outer_lengths = self.exact_micro_schedule(batch, s_index, terminal)
            print(
                "[memory-debug] rank=%d step=%d states=%s/%s/%s lengths=direct:%s midpoint:%s outer:%s alloc=%.2fGB reserved=%.2fGB"
                % (
                    int(self.global_rank),
                    int(self.global_step),
                    batch["state_t_idx"].detach().cpu().tolist(),
                    batch["state_tdt_idx"].detach().cpu().tolist(),
                    batch["state_s_idx"].detach().cpu().tolist(),
                    direct_lengths.detach().cpu().tolist(),
                    midpoint_lengths.detach().cpu().tolist(),
                    outer_lengths.detach().cpu().tolist(),
                    torch.cuda.memory_allocated(self.device) / (1024 ** 3),
                    torch.cuda.memory_reserved(self.device) / (1024 ** 3),
                ),
                flush=True,
            )

        # Both consistency targets and the numerical student midpoint are
        # materialized without a graph.  Sparse coordinate maps are released
        # before the differentiable EMA VJP pass.
        with torch.no_grad():
            inner_target = self.ctm_forward(
                x_tdt,
                tdt_index,
                s_index,
                batch,
                model_source="student",
                state_gap=self.batch_state_gap(batch, "state_tdt_idx", "state_s_idx"),
            ).transition
            target = self.ctm_forward(
                inner_target,
                s_index,
                terminal,
                batch,
                model_source="target",
                state_gap=outer_gap,
            ).transition.detach()
        self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)

        with torch.no_grad():
            inner_value = self.ctm_forward(
                source,
                t_index,
                s_index,
                batch,
                model_source="student",
                state_gap=self.batch_state_gap(batch, "state_t_idx", "state_s_idx"),
            ).transition.detach()
        self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)

        inner_leaf = inner_value.requires_grad_(True)
        # Long cached intervals (25/50 micro matches) can make the frozen EMA
        # target U-Net itself exceed an 80 GB H100 when its input Jacobian is
        # requested.  The Student graph has already been released above, so
        # checkpointing only this isolated target VJP is both safe and exact:
        # forward activations are discarded and recomputed during autograd.grad.
        def target_transition(input_points: torch.Tensor) -> torch.Tensor:
            return self.ctm_forward(
                input_points,
                s_index,
                terminal,
                batch,
                model_source="target",
                state_gap=outer_gap,
            ).transition

        estimate = checkpoint(
            target_transition,
            inner_leaf,
            use_reentrant=False,
            preserve_rng_state=False,
        )
        breakdown = self.objective(source, estimate, target)
        coverage = (
            gt_coverage_loss(estimate, batch["pcd_full"].to(self.device), self.config.loss)
            if self.config.loss.gt_coverage_weight > 0
            else estimate.new_zeros(())
        )
        ctm_output_gradient_norm = output_gradient_norm(breakdown.total, estimate)
        coverage_output_gradient_norm = output_gradient_norm(
            float(self.config.loss.gt_coverage_weight) * coverage,
            estimate,
        )
        outer_loss = (
            breakdown.total
            + float(self.config.loss.gt_coverage_weight) * coverage
        )
        input_vjp = torch.autograd.grad(outer_loss, inner_leaf, retain_graph=False)[0].detach()

        detached_breakdown = LossBreakdown(
            total=breakdown.total.detach(),
            align=breakdown.align.detach(),
            pred_to_teacher=breakdown.pred_to_teacher.detach(),
            teacher_to_pred=breakdown.teacher_to_pred.detach(),
            delta_prediction=breakdown.delta_prediction.detach(),
            delta_target=breakdown.delta_target.detach(),
        )
        detached_estimate = estimate.detach()
        detached_coverage = coverage.detach()
        base_mask = batch["state_tdt_idx"].to(self.device) == batch["state_s_idx"].to(self.device)
        base_count = int(base_mask.sum())
        non_base_count = int((~base_mask).sum())

        del outer_loss, coverage, breakdown, estimate, inner_leaf, inner_value, target, inner_target
        self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)
        return (
            detached_breakdown,
            detached_estimate,
            input_vjp,
            detached_coverage,
            ctm_output_gradient_norm.detach(),
            coverage_output_gradient_norm.detach(),
            base_count,
            non_base_count,
        )

    def compute_ctm_objective(self, batch: dict) -> Tuple[LossBreakdown, torch.Tensor, int, int]:
        """Compatibility wrapper for existing objective probes."""
        breakdown, estimate, _, base_count, non_base_count = (
            CTMDistillationModule.compute_ctm_outputs(self, batch)
        )
        return breakdown, estimate, base_count, non_base_count

    def gt_refine_scale(self, epoch: Optional[int] = None) -> float:
        current = int(self.current_epoch if epoch is None else epoch)
        start = int(self.config.loss.teacher_fidelity_epochs)
        if current < start:
            return 0.0
        ramp = max(1, int(self.config.loss.gt_refine_ramp_epochs))
        progress = min(1.0, float(current - start + 1) / float(ramp))
        if self.config.loss.gt_refine_schedule == "cosine":
            progress = 0.5 - 0.5 * float(np.cos(np.pi * progress))
        return float(self.config.loss.gt_refine_max_scale) * progress

    def terminal_gt_refinement(
        self,
        batch: dict,
        return_output: bool = False,
        segment_index: Optional[int] = None,
    ):
        """Train the terminal segment or one student-distributed rollout segment."""
        value = batch["rollout_start"].to(self.device)
        schedules = batch["rollout_timesteps"].to(self.device).long()
        if schedules.ndim != 2 or schedules.shape[1] != self.config.eval.sample_steps + 1:
            raise ValueError("GT refinement requires the configured deployment rollout schedule")
        if bool((schedules != schedules[:1]).any()):
            raise ValueError("GT refinement batch contains incompatible rollout schedules")
        schedule = schedules[0].tolist()
        rollout_batch = {
            "pcd_part": batch["pcd_part"].to(self.device),
            "mean": batch["mean"].to(self.device),
            "std": batch["std"].to(self.device),
            # The trajectory dataset already collates the exact timetable for
            # every cached state.  Reuse it here; the old validation-derived
            # construction referenced variables that do not exist in the
            # training path and only failed once GT refinement became active.
            "trajectory_state_timesteps": batch[
                "trajectory_state_timesteps"
            ].to(self.device).long(),
        }
        batch_size = value.shape[0]
        teacher_states = batch.get("rollout_teacher_states")
        if teacher_states is None:
            raise ValueError("GT refinement requires rollout_teacher_states")
        teacher_states = teacher_states.to(self.device)
        if teacher_states.shape[1] != len(schedule):
            raise ValueError("rollout teacher anchors do not match the deployment schedule")
        if segment_index is not None:
            segment_index = int(segment_index)
            if not 0 <= segment_index < len(schedule) - 1:
                raise ValueError("GT rollout segment index is outside the deployment schedule")
        elif self.config.loss.gt_rollout_segment_mode == "on_policy":
            segment_index = int(
                torch.randint(0, len(schedule) - 1, (1,), device=self.device).item()
            )
        elif self.config.loss.gt_rollout_segment_mode == "balanced_cycle":
            segment_index = int(self.global_step) % (len(schedule) - 1)
        else:
            segment_index = len(schedule) - 2

        for prior_index in range(segment_index):
            start = schedule[prior_index]
            end = schedule[prior_index + 1]
            t_index = torch.full((batch_size,), int(start), dtype=torch.long, device=self.device)
            s_index = torch.full((batch_size,), int(end), dtype=torch.long, device=self.device)
            with torch.no_grad():
                value = value + self.forward(value, t_index, s_index, rollout_batch)
            self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)
        t_index = torch.full(
            (batch_size,), int(schedule[segment_index]), dtype=torch.long, device=self.device
        )
        s_index = torch.full(
            (batch_size,), int(schedule[segment_index + 1]), dtype=torch.long, device=self.device
        )
        prediction = value + self.forward(value, t_index, s_index, rollout_batch)
        if segment_index == len(schedule) - 2:
            breakdown = gt_refinement_loss(
                prediction,
                batch["pcd_full"].to(self.device),
                self.config.loss,
                teacher=teacher_states[:, -1],
                geometry=batch.get("geometry"),
                max_range=self.config.data.max_range,
            )
        else:
            anchor = symmetric_nearest_smooth_l1(
                prediction,
                teacher_states[:, segment_index + 1],
                workers=self.config.loss.nearest_neighbor_workers,
            )
            if self.config.loss.sparse_support_weight > 0:
                support, support_diagnostics = sparse_support_calibration_loss(
                    prediction,
                    teacher_states[:, segment_index + 1],
                    self.config.loss.voxel_sizes,
                    self.config.loss.voxel_scale_weights,
                    self.config.data.max_range,
                    self.config.loss.sparse_support_focal_gamma,
                    self.config.loss.sparse_support_density_margin,
                )
            else:
                support = prediction.sum() * 0.0
                support_diagnostics = {}
            zero = prediction.sum() * 0.0
            breakdown = GTRefinementBreakdown(
                float(self.config.loss.gt_on_policy_anchor_weight) * anchor
                + float(self.config.loss.sparse_support_weight) * support,
                zero,
                zero,
                zero,
                zero,
                anchor,
                zero,
                zero,
                zero,
                zero,
                support,
                zero,
                zero,
                zero,
                zero,
                zero,
                support_diagnostics,
            )
        self.log(
            "train/gt_rollout_segment",
            float(segment_index),
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )
        return (breakdown, prediction) if return_output else breakdown

    def dsm_loss(
        self,
        batch: dict,
        generator: Optional[torch.Generator] = None,
        return_output: bool = False,
    ):
        clean = batch["pcd_full"].to(self.device)
        batch_size = clean.shape[0]
        limit = self.config.sampler.diffusion_timesteps
        index = torch.randint(
            1, max(limit, 2), (batch_size,), dtype=torch.long, device=self.device, generator=generator
        )
        sigma = self.noise_schedule.noise_level(index, clean.dtype)
        noise = torch.randn(
            clean.shape,
            dtype=clean.dtype,
            device=clean.device,
            generator=generator,
        )
        noisy = clean + noise * sigma[:, None, None]
        # DSM requests the inner D_theta at the CTM identity boundary s=t.
        # Radius attention must therefore receive this zero transition gap,
        # not the unrelated distance from t to the clean endpoint.
        dsm_gap = self.diffusion_state_gap(index, index)
        output = self.ctm_forward(
            noisy,
            index,
            index,
            batch,
            model_source="student",
            state_gap=dsm_gap,
        )
        loss = F.mse_loss(output.denoised, clean)
        return (loss, output.denoised) if return_output else loss


    def reentry_loss(
        self, batch: dict, return_output: bool = False, return_details: bool = False
    ):
        mask = batch["state_tdt_idx"].to(self.device) < batch["state_s_idx"].to(self.device)
        if not bool(mask.any()):
            zero = torch.zeros((), device=self.device)
            if return_details:
                return zero, None
            return (zero, None) if return_output else zero
        source = batch["x_t"].to(self.device)[mask]
        teacher = batch["x_s_teacher"].to(self.device)[mask]
        t_index = batch["t_index"].to(self.device)[mask]
        middle_index = batch["tdt_index"].to(self.device)[mask]
        end_index = batch["s_index"].to(self.device)[mask]
        sub_batch = self.subset_batch(batch, mask)
        first_gap = self.batch_state_gap(batch, "state_t_idx", "state_tdt_idx")[mask]
        second_gap = self.batch_state_gap(batch, "state_tdt_idx", "state_s_idx")[mask]
        with torch.no_grad():
            middle = source + self.forward(source, t_index, middle_index, sub_batch, state_gap=first_gap)
        final_prediction = middle + self.forward(middle, middle_index, end_index, sub_batch, state_gap=second_gap)
        loss = self.objective(middle, final_prediction, teacher).total
        if return_details:
            return loss, {
                "mask": mask,
                "source": middle,
                "prediction": final_prediction,
                "teacher": teacher,
            }
        return (loss, final_prediction) if return_output else loss

    def _log_breakdown(self, prefix: str, breakdown: LossBreakdown, batch_size: int) -> None:
        for name, value in breakdown.detached_scalars().items():
            self.log(
                "%s/loss_ctm_%s" % (prefix, name),
                value,
                on_step=prefix == "train",
                on_epoch=True,
                batch_size=batch_size,
            )
        for name, value in delta_statistics(
            breakdown.delta_prediction,
            breakdown.delta_target,
        ).items():
            self.log(
                "%s/%s" % (prefix, name),
                value,
                on_step=prefix == "train",
                on_epoch=True,
                batch_size=batch_size,
            )

    def _backward_branch(self, loss: torch.Tensor, synchronize: bool) -> None:
        strategy = self.trainer.strategy
        context = (
            nullcontext()
            if synchronize or not hasattr(strategy, "block_backward_sync")
            else strategy.block_backward_sync()
        )
        with context:
            self.manual_backward(loss)

    def _all_ranks_finite(self, *values: torch.Tensor) -> bool:
        finite = torch.stack([torch.isfinite(value.detach()).all() for value in values]).all()
        flag = finite.to(device=self.device, dtype=torch.int32)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())

    def _reject_nonfinite_update(
        self,
        optimizer,
        stage: int,
        batch_size: int,
        zero: torch.Tensor,
    ) -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        self.log("train/update_applied", 0.0, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/skipped_nonfinite", 1.0, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/nonfinite_stage", float(stage), on_step=True, on_epoch=True, batch_size=batch_size)
        self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)
        return zero.detach()

    def training_step(self, batch: dict, batch_index: int):
        if self.config.loss.training_objective == "direct_path":
            return self.direct_path_training_step(batch, batch_index)
        optimizer = self.optimizers()
        optimizer.zero_grad(set_to_none=True)
        batch_size = int(batch["x_t"].shape[0])
        has_reentry = self.config.loss.rollout_reentry_weight > 0 and bool(
            (
                batch["state_tdt_idx"].to(self.device)
                < batch["state_s_idx"].to(self.device)
            ).any()
        )
        has_dsm = self.config.loss.dsm_weight > 0
        gt_scale = self.gt_refine_scale()
        has_gt_refine = gt_scale > 0.0
        component_gradient_norms: Dict[str, torch.Tensor] = {}

        triplet_consistency = (
            self.config.loss.training_objective == "triplet_consistency"
        )
        exact_vjp = (
            self.config.model.variant == "exact_path_recurrent"
            and not triplet_consistency
        )
        if triplet_consistency:
            (
                breakdown,
                prediction,
                direct_prediction,
                base_count,
                non_base_count,
                path_aux,
            ) = self.compute_triplet_consistency_outputs(batch)
            coverage = (
                gt_coverage_loss(prediction, batch["pcd_full"].to(self.device), self.config.loss)
                if self.config.loss.gt_coverage_weight > 0
                else prediction.new_zeros(())
            )
            ctm_surrogate = (
                breakdown.total
                + float(self.config.loss.gt_coverage_weight) * coverage
            )
            ctm_output_gradient_norm = output_gradient_norm(breakdown.total, prediction)
            coverage_output_gradient_norm = output_gradient_norm(
                float(self.config.loss.gt_coverage_weight) * coverage,
                prediction,
            )
        elif exact_vjp:
            (
                breakdown,
                prediction,
                ctm_input_vjp,
                coverage,
                ctm_output_gradient_norm,
                coverage_output_gradient_norm,
                base_count,
                non_base_count,
            ) = self.compute_exact_ctm_vjp(batch)
            direct_output = self.ctm_forward(
                batch["x_t"].to(self.device),
                batch["t_index"].to(self.device),
                batch["s_index"].to(self.device),
                batch,
                model_source="student",
                state_gap=self.batch_state_gap(batch, "state_t_idx", "state_s_idx"),
            )
            direct_prediction = direct_output.transition
            path_aux = direct_output.path_aux
            # This expression is numerically zero but has derivative
            # `ctm_input_vjp` with respect to direct_prediction.  It applies
            # the already-computed frozen-target VJP to the online network
            # without changing the CTM objective or holding both sparse graphs.
            ctm_surrogate = (
                (direct_prediction - direct_prediction.detach()) * ctm_input_vjp
            ).sum()
        else:
            # Radius CTM retains the original joint autograd path so this
            # memory fix changes only the exact-recurrent control experiment.
            (
                breakdown,
                prediction,
                direct_prediction,
                base_count,
                non_base_count,
                path_aux,
            ) = self.compute_ctm_outputs(batch, return_path_aux=True)
            coverage = (
                gt_coverage_loss(prediction, batch["pcd_full"].to(self.device), self.config.loss)
                if self.config.loss.gt_coverage_weight > 0
                else prediction.new_zeros(())
            )
            ctm_surrogate = (
                breakdown.total
                + float(self.config.loss.gt_coverage_weight) * coverage
            )
            ctm_output_gradient_norm = output_gradient_norm(breakdown.total, prediction)
            coverage_output_gradient_norm = output_gradient_norm(
                float(self.config.loss.gt_coverage_weight) * coverage,
                prediction,
            )
        zero = prediction.new_zeros(())
        teacher_breakdown = teacher_fidelity_loss(
            batch["x_t"].to(self.device),
            direct_prediction,
            batch["x_s_teacher"].to(self.device),
            self.config.loss,
        )
        if self.config.model.variant == "exact_path_recurrent":
            micro_position, micro_direction, micro_free = self.exact_micro_losses(
                batch["x_t"].to(self.device), batch, aux=path_aux
            )
        else:
            micro_position = micro_direction = micro_free = zero
        matcher_aux = (
            float(self.config.loss.path_micro_weight) * micro_position
            + float(self.config.loss.path_micro_direction_weight) * micro_direction
            + float(self.config.loss.path_free_space_weight) * micro_free
        )
        primary = (
            ctm_surrogate
            + teacher_breakdown.total
            + matcher_aux
        )
        if not self._all_ranks_finite(
            primary,
            prediction,
            direct_prediction,
            breakdown.delta_target,
            ctm_input_vjp if exact_vjp else ctm_surrogate,
        ):
            zero = prediction.new_zeros(())
            del primary, coverage, breakdown, teacher_breakdown, matcher_aux, prediction, direct_prediction
            return self._reject_nonfinite_update(optimizer, 1, batch_size, zero)
        component_gradient_norms["ctm"] = ctm_output_gradient_norm
        component_gradient_norms["teacher_fidelity"] = output_gradient_norm(
            teacher_breakdown.total, direct_prediction
        )
        component_gradient_norms["gt_coverage"] = coverage_output_gradient_norm
        ctm_value = breakdown.total.detach()
        teacher_value = teacher_breakdown.total.detach()
        coverage_value = coverage.detach()
        matcher_value = matcher_aux.detach()
        self._backward_branch(
            primary, synchronize=not (has_reentry or has_dsm or has_gt_refine)
        )
        self._log_breakdown("train", breakdown, batch_size)
        for name, value in teacher_breakdown.detached_scalars().items():
            self.log(
                "train/loss_teacher_%s" % name,
                value,
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )
        self.log("train/loss_matcher_micro_position", micro_position.detach(), on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/loss_matcher_micro_direction", micro_direction.detach(), on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/loss_matcher_free_space", micro_free.detach(), on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/loss_matcher_total", matcher_value, on_step=True, on_epoch=True, batch_size=batch_size)
        del primary, coverage, breakdown, teacher_breakdown, matcher_aux, prediction, direct_prediction
        self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)

        # Sparse branches are backpropagated one at a time. DDP synchronization
        # stays disabled until the final active branch, so the accumulated
        # parameter gradient is identical to a summed loss with one all-reduce.
        reentry_value = zero.detach()
        component_gradient_norms["reentry"] = zero.detach()
        if has_reentry:
            reentry, reentry_output = self.reentry_loss(batch, return_output=True)
            weighted_reentry = self.config.loss.rollout_reentry_weight * reentry
        else:
            reentry = zero
            reentry_output = None
            weighted_reentry = zero
        if not self._all_ranks_finite(weighted_reentry, reentry):
            del weighted_reentry, reentry, reentry_output
            return self._reject_nonfinite_update(optimizer, 2, batch_size, zero)
        if has_reentry:
            component_gradient_norms["reentry"] = output_gradient_norm(
                weighted_reentry,
                reentry_output,
            )
            reentry_value = reentry.detach()
            self._backward_branch(
                weighted_reentry, synchronize=not (has_dsm or has_gt_refine)
            )
            del weighted_reentry, reentry, reentry_output
            self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)

        dsm_value = zero.detach()
        component_gradient_norms["dsm"] = zero.detach()
        if has_dsm:
            dsm, dsm_output = self.dsm_loss(batch, return_output=True)
            weighted_dsm = self.config.loss.dsm_weight * dsm
            if not self._all_ranks_finite(weighted_dsm, dsm):
                del weighted_dsm, dsm, dsm_output
                return self._reject_nonfinite_update(optimizer, 3, batch_size, zero)
            component_gradient_norms["dsm"] = output_gradient_norm(weighted_dsm, dsm_output)
            dsm_value = dsm.detach()
            self._backward_branch(weighted_dsm, synchronize=not has_gt_refine)
            del weighted_dsm, dsm, dsm_output
            self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)

        gt_value = zero.detach()
        component_gradient_norms["gt_refine"] = zero.detach()
        if has_gt_refine:
            gt_breakdown, gt_output = self.terminal_gt_refinement(batch, return_output=True)
            weighted_gt = float(gt_scale) * gt_breakdown.total
            if not self._all_ranks_finite(weighted_gt, gt_output):
                del weighted_gt, gt_breakdown, gt_output
                return self._reject_nonfinite_update(optimizer, 4, batch_size, zero)
            component_gradient_norms["gt_refine"] = output_gradient_norm(weighted_gt, gt_output)
            for name, component in gt_breakdown.weighted_components(self.config.loss).items():
                component_gradient_norms["gt_%s" % name] = output_gradient_norm(
                    float(gt_scale) * component, gt_output
                )
            gt_value = gt_breakdown.total.detach()
            self._backward_branch(weighted_gt, synchronize=True)
            for name, value in gt_breakdown.detached_scalars().items():
                self.log(
                    "train/loss_gt_%s" % name,
                    value,
                    on_step=True,
                    on_epoch=True,
                    batch_size=batch_size,
                )
            del weighted_gt, gt_breakdown, gt_output
            self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)

        trainable_parameters = [parameter for parameter in self.parameters() if parameter.requires_grad]
        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=self.config.trainer.gradient_clip_norm,
        )
        if not self._all_ranks_finite(grad_norm):
            return self._reject_nonfinite_update(optimizer, 5, batch_size, zero)
        optimizer.step()
        self.update_target_ema()
        total_value = (
            ctm_value
            + teacher_value
            + matcher_value
            + self.config.loss.gt_coverage_weight * coverage_value
            + self.config.loss.rollout_reentry_weight * reentry_value
            + self.config.loss.dsm_weight * dsm_value
            + float(gt_scale) * gt_value
        )
        self.log("train/loss_gt_coverage", coverage_value, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/loss_reentry", reentry_value, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/loss_dsm", dsm_value, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/gt_refine_scale", float(gt_scale), on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/loss", total_value, prog_bar=True, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/grad_norm", grad_norm.detach(), on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/update_applied", 1.0, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/skipped_nonfinite", 0.0, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/nonfinite_stage", 0.0, on_step=True, on_epoch=True, batch_size=batch_size)
        for name, value in component_gradient_norms.items():
            self.log(
                "train/grad_norm_%s_output" % name,
                value,
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )
        for name, value in {
            "ctm": 1.0,
            "teacher_fidelity": 1.0,
            "gt_coverage": self.config.loss.gt_coverage_weight,
            "reentry": self.config.loss.rollout_reentry_weight,
            "dsm": self.config.loss.dsm_weight,
            "gt_refine": gt_scale,
        }.items():
            self.log(
                "train/effective_weight_%s" % name,
                float(value),
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )
        self.log("train/base_cases", float(base_count), on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/target_cases", float(non_base_count), on_step=True, on_epoch=True, batch_size=batch_size)
        self.sparse_runtime.cleanup(int(self.global_step))
        return total_value

    def _validation_generator(self, batch: dict) -> torch.Generator:
        identity = "|".join(str(path) for path in batch.get("trajectory_path", ()))
        digest = hashlib.sha256(identity.encode("utf-8")).digest()
        seed = (self.config.trainer.seed + int.from_bytes(digest[:8], "little")) % (2**63 - 1)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        return generator

    def _accumulate_validation(self, name: str, value, count: int = 1) -> None:
        scalar = torch.as_tensor(value, dtype=torch.float64, device=self.device).detach()
        weight = float(count)
        if name not in self._validation_sums:
            self._validation_sums[name] = torch.zeros((), dtype=torch.float64, device=self.device)
            self._validation_counts[name] = torch.zeros((), dtype=torch.float64, device=self.device)
        self._validation_sums[name] += scalar * weight
        self._validation_counts[name] += weight

    def _accumulate_validation_total(self, name: str, value) -> None:
        scalar = torch.as_tensor(value, dtype=torch.float64, device=self.device).detach()
        if name not in self._validation_raw_totals:
            self._validation_raw_totals[name] = torch.zeros(
                (), dtype=torch.float64, device=self.device
            )
        self._validation_raw_totals[name] += scalar

    def _expected_validation_metrics(self) -> list[str]:
        if self.config.loss.training_objective == "direct_path":
            names = {
                "val/loss",
                "val/path_total",
                "val/path_all",
                "val/path_motion",
                "val/path_density",
                "val/path_partial_distance",
                "val/path_micro_position",
                "val/path_micro_direction",
                "val/path_free_space",
                "val/path_gt_refinement",
                "val/path_gt_scale",
                "val/path_teacher_total",
                "val/path_teacher_aligned",
                "val/path_teacher_direction",
                "val/path_teacher_magnitude",
                "val/teacher_gt_chamfer",
            }
            for gap in self.config.sampler.validation_gaps:
                direct_prefix = "val/path_gap_%d" % int(gap)
                for suffix in (
                    "move_ratio", "cosine", "projection_ratio",
                    "aligned_error_mean", "aligned_error_p50", "aligned_error_p90",
                ):
                    names.add("%s/%s" % (direct_prefix, suffix))
        else:
            names = {
                "val/loss_ctm_total",
                "val/loss_ctm_align",
                "val/loss_ctm_p2t",
                "val/loss_ctm_t2p",
                "val/loss_teacher_total",
                "val/loss_teacher_align",
                "val/loss_teacher_p2t",
                "val/loss_teacher_t2p",
                "val/loss_teacher_direction",
                "val/loss_teacher_magnitude",
                "val/delta_pred_norm",
                "val/delta_target_norm",
                "val/delta_norm_ratio",
                "val/delta_cosine",
                "val/delta_projection_ratio",
                "val/loss_gt_coverage",
                "val/loss_reentry",
                "val/loss_dsm",
                "val/loss",
                "val/teacher_gt_chamfer",
                "val/teacher/pred_to_gt_chamfer",
                "val/teacher/gt_to_pred_chamfer",
            }
            if self.config.model.variant == "exact_path_recurrent":
                names.update(
                    {
                        "val/loss_matcher_micro_position",
                        "val/loss_matcher_micro_direction",
                        "val/loss_matcher_free_space",
                        "val/loss_matcher_total",
                    }
                )
            for gap in self.config.sampler.validation_gaps:
                prefix = "val/gap_%d" % int(gap)
                for suffix in (
                    "loss_ctm_total", "loss_ctm_align", "loss_ctm_p2t", "loss_ctm_t2p",
                    "delta_pred_norm", "delta_target_norm", "delta_norm_ratio",
                    "delta_cosine", "delta_projection_ratio", "grad_norm_ctm_output",
                    "grad_norm_teacher_output",
                    "grad_norm_align_output", "grad_norm_p2t_output", "grad_norm_t2p_output",
                    "grad_norm_teacher_align_output", "grad_norm_teacher_p2t_output",
                    "grad_norm_teacher_t2p_output", "grad_norm_teacher_direction_output",
                    "grad_norm_teacher_magnitude_output", "loss_reentry", "loss_dsm",
                    "grad_norm_reentry_output", "grad_norm_dsm_output",
                ):
                    names.add("%s/%s" % (prefix, suffix))
        for _, metric_group in validation_rollout_sources(
            self.config.eval.model_source,
            self.config.eval.compare_student_during_validation,
        ):
            prefix = "val" if metric_group is None else "val/%s" % metric_group
            for steps in self.config.eval.compare_steps:
                names.add("%s/rollout_%d/teacher_chamfer" % (prefix, steps))
                names.add("%s/rollout_%d/gt_chamfer" % (prefix, steps))
                if steps == self.config.eval.sample_steps:
                    names.add("%s/teacher_chamfer" % prefix)
                    names.add("%s/gt_chamfer" % prefix)
                    names.add("%s/pred_to_gt_chamfer" % prefix)
                    names.add("%s/gt_to_pred_chamfer" % prefix)
                    names.add("val_gt_chamfer" if metric_group is None else "val_student_gt_chamfer")
        return sorted(names)

    def on_validation_epoch_start(self) -> None:
        names = self._expected_validation_metrics()
        self._validation_sums = {
            name: torch.zeros((), dtype=torch.float64, device=self.device) for name in names
        }
        self._validation_counts = {
            name: torch.zeros((), dtype=torch.float64, device=self.device) for name in names
        }
        self._validation_raw_totals = {}
        self._validation_diagnostics = {}
        self._validation_started_at = time.monotonic()
        self._validation_max_frame_seconds = 0.0
        self._validation_frame_count = 0
        self._freeze_target()

    def on_validation_epoch_end(self) -> None:
        names = sorted(self._validation_sums)
        metric_stats = torch.stack(
            [value for name in names for value in (self._validation_sums[name], self._validation_counts[name])]
            + [torch.tensor(float(self._validation_frame_count), dtype=torch.float64, device=self.device)]
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(metric_stats, op=dist.ReduceOp.SUM)
        for metric_index, name in enumerate(names):
            total, count = metric_stats[2 * metric_index : 2 * metric_index + 2]
            mean = (total / count.clamp_min(1.0)).float()
            self.log(
                name,
                mean,
                on_step=False,
                on_epoch=True,
                prog_bar=name in {"val/loss", "val/gt_chamfer", "val/teacher_gt_chamfer"},
                sync_dist=False,
            )

        if self._record_initial_validation:
            index = {name: position for position, name in enumerate(names)}
            aliases = {
                "val/initial_target_gt_chamfer": "val_gt_chamfer",
                "val/initial_student_gt_chamfer": "val_student_gt_chamfer",
            }
            for alias, source in aliases.items():
                if source in index:
                    position = index[source]
                    value = metric_stats[2 * position] / metric_stats[2 * position + 1].clamp_min(1.0)
                    self.log(alias, value.float(), on_epoch=True, sync_dist=False)
            if self._initial_student_target_parameter_diff is not None:
                self.log(
                    "val/initial_student_target_parameter_diff",
                    torch.tensor(
                        self._initial_student_target_parameter_diff,
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    on_epoch=True,
                    sync_dist=False,
                )
            self._record_initial_validation = False

        raw_names = sorted(self._validation_raw_totals)
        if raw_names:
            raw_stats = torch.stack([self._validation_raw_totals[name] for name in raw_names])
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(raw_stats, op=dist.ReduceOp.SUM)
            reduced_raw = {name: raw_stats[index] for index, name in enumerate(raw_names)}
            metric_prefixes = sorted(
                {name.rsplit("/", 1)[0] for name in raw_names if name.endswith("/intersection")}
            )
            derived = {}
            for prefix in metric_prefixes:
                intersection = reduced_raw[prefix + "/intersection"]
                union = reduced_raw[prefix + "/union"]
                pred_occupied = reduced_raw[prefix + "/pred_occupied"]
                ref_occupied = reduced_raw[prefix + "/ref_occupied"]
                derived[prefix] = intersection / union.clamp_min(1.0)
                self.log(prefix + "/precision", (intersection / pred_occupied.clamp_min(1.0)).float(), on_epoch=True, sync_dist=False)
                self.log(prefix + "/recall", (intersection / ref_occupied.clamp_min(1.0)).float(), on_epoch=True, sync_dist=False)
                self.log(prefix, derived[prefix].float(), on_epoch=True, sync_dist=False)
            detail_02 = derived.get("val/iou_%s" % voxel_size_label(0.2), torch.zeros((), device=self.device))
            detail_01 = derived.get("val/iou_%s" % voxel_size_label(0.1), torch.zeros((), device=self.device))
            detail_score = 0.7 * detail_02 + 0.3 * detail_01
            chamfer_names = {name: index for index, name in enumerate(names)}
            chamfer_index = chamfer_names.get("val_gt_chamfer")
            chamfer = (
                metric_stats[2 * chamfer_index] / metric_stats[2 * chamfer_index + 1].clamp_min(1.0)
                if chamfer_index is not None
                else torch.zeros_like(detail_score)
            )
            self.log("val_detail_score", detail_score.float(), on_epoch=True, prog_bar=True, sync_dist=False)
            self.log("val_detail_rank", (detail_score - 1e-4 * chamfer).float(), on_epoch=True, prog_bar=True, sync_dist=False)

        for name, values in sorted(self._validation_diagnostics.items()):
            if values:
                self.log(name, torch.stack(values).mean().to(self.device), on_epoch=True, sync_dist=False)

        frame_count = metric_stats[-1].float()
        max_stats = torch.tensor(
            [time.monotonic() - self._validation_started_at, self._validation_max_frame_seconds],
            dtype=torch.float64,
            device=self.device,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(max_stats, op=dist.ReduceOp.MAX)
        self.log("val/frame_count", frame_count, on_epoch=True, sync_dist=False)
        self.log("val/runtime_seconds", max_stats[0].float(), on_epoch=True, sync_dist=False)
        self.log("val/max_frame_seconds", max_stats[1].float(), on_epoch=True, sync_dist=False)
        self._validation_sums = {}
        self._validation_counts = {}
        self._validation_raw_totals = {}
        self._validation_diagnostics = {}

    @torch.no_grad()
    def validation_step(self, batch: dict, batch_index: int):
        if self.config.loss.training_objective == "direct_path":
            frame_started = time.monotonic()
            breakdown, source, prediction, target = self.direct_path_outputs(batch)
            batch_size = int(source.shape[0])
            for name, value in breakdown.detached_scalars().items():
                self._accumulate_validation("val/path_%s" % name, value, batch_size)
            self._accumulate_validation(
                "val/path_move_ratio",
                torch.linalg.vector_norm(prediction - source, dim=-1).mean()
                / torch.linalg.vector_norm(target - source, dim=-1).mean().clamp_min(1e-6),
                batch_size,
            )
            self._accumulate_validation(
                "val/path_cosine",
                F.cosine_similarity(
                    (prediction - source).flatten(0, 1),
                    (target - source).flatten(0, 1),
                    dim=-1,
                ).mean(),
                batch_size,
            )
            pred_delta = prediction - source
            target_delta = target - source
            target_norm = torch.linalg.vector_norm(target_delta, dim=-1)
            moving = target_norm >= float(self.config.loss.teacher_min_displacement)
            aligned = F.smooth_l1_loss(pred_delta, target_delta)
            if bool(moving.any()):
                direction = (
                    1.0
                    - F.cosine_similarity(pred_delta[moving], target_delta[moving], dim=-1)
                ).mean()
                pred_norm = torch.linalg.vector_norm(pred_delta[moving], dim=-1).clamp_min(1e-6)
                magnitude = (
                    torch.log(pred_norm) - torch.log(target_norm[moving].clamp_min(1e-6))
                ).abs().mean()
            else:
                direction = aligned.new_zeros(())
                magnitude = aligned.new_zeros(())
            self._accumulate_validation("val/path_teacher_aligned", aligned, batch_size)
            self._accumulate_validation("val/path_teacher_direction", direction, batch_size)
            self._accumulate_validation("val/path_teacher_magnitude", magnitude, batch_size)
            self._accumulate_validation(
                "val/path_teacher_total", aligned + direction + magnitude, batch_size
            )
            self._accumulate_validation(
                "val/path_gt_scale", self.gt_refine_scale(), batch_size
            )
            pred_delta = prediction - source
            target_delta = target - source
            target_norm = torch.linalg.vector_norm(target_delta, dim=-1)
            active = target_norm >= float(self.config.loss.teacher_min_displacement)
            gap_values = batch["state_s_idx"].to(self.device).long() - batch["state_t_idx"].to(self.device).long()
            for gap_value in torch.unique(gap_values).tolist():
                gap_mask = gap_values == int(gap_value)
                if not bool(gap_mask.any()):
                    continue
                local_pred = pred_delta[gap_mask]
                local_target = target_delta[gap_mask]
                local_norm = target_norm[gap_mask]
                local_active = active[gap_mask]
                if bool(local_active.any()):
                    pred_active = local_pred[local_active]
                    target_active = local_target[local_active]
                    target_active_norm = local_norm[local_active]
                    pred_active_norm = torch.linalg.vector_norm(pred_active, dim=-1)
                    ratio = pred_active_norm.mean() / target_active_norm.mean().clamp_min(1e-6)
                    cosine = F.cosine_similarity(pred_active, target_active, dim=-1).mean()
                    projection = (pred_active * target_active).sum(dim=-1).div(
                        target_active_norm.square().clamp_min(1e-6)
                    ).mean()
                else:
                    ratio = local_pred.new_zeros(())
                    cosine = local_pred.new_zeros(())
                    projection = local_pred.new_zeros(())
                error = torch.linalg.vector_norm(local_pred - local_target, dim=-1)
                prefix = "val/path_gap_%d" % int(gap_value)
                self._accumulate_validation(prefix + "/move_ratio", ratio, int(gap_mask.sum()))
                self._accumulate_validation(prefix + "/cosine", cosine, int(gap_mask.sum()))
                self._accumulate_validation(prefix + "/projection_ratio", projection, int(gap_mask.sum()))
                self._accumulate_validation(prefix + "/aligned_error_mean", error.mean(), int(gap_mask.sum()))
                self._accumulate_validation(prefix + "/aligned_error_p50", torch.quantile(error, 0.50), int(gap_mask.sum()))
                self._accumulate_validation(prefix + "/aligned_error_p90", torch.quantile(error, 0.90), int(gap_mask.sum()))
            self._accumulate_validation("val/loss", breakdown.total, batch_size)
            rollout_metrics, occupancy_totals = self._rollout_validation(batch)
            for name, value in rollout_metrics.items():
                self._accumulate_validation(name, value, batch_size)
            for name, value in occupancy_totals.items():
                self._accumulate_validation_total(name, value)
            self._validation_frame_count += batch_size
            self._validation_max_frame_seconds = max(
                self._validation_max_frame_seconds,
                (time.monotonic() - frame_started) / batch_size,
            )
            self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)
            return breakdown.total
        frame_started = time.monotonic()
        batch_size = int(batch["x_t"].shape[0])
        self._capture_sparse_diagnostics = batch_index == 0
        if self._capture_sparse_diagnostics:
            for network in (self.student, self.target_student):
                if network is not None:
                    network.record_match_distance = True
        if self.config.loss.training_objective == "triplet_consistency":
            (
                breakdown,
                prediction,
                direct_prediction,
                _,
                _,
                path_aux,
            ) = self.compute_triplet_consistency_outputs(batch)
        else:
            (
                breakdown,
                prediction,
                direct_prediction,
                _,
                _,
                path_aux,
            ) = self.compute_ctm_outputs(batch, return_path_aux=True)
        zero = prediction.new_zeros(())
        teacher_breakdown = teacher_fidelity_loss(
            batch["x_t"].to(self.device),
            direct_prediction,
            batch["x_s_teacher"].to(self.device),
            self.config.loss,
        )
        if self.config.model.variant == "exact_path_recurrent":
            micro_position, micro_direction, micro_free = self.exact_micro_losses(
                batch["x_t"].to(self.device), batch, aux=path_aux
            )
        else:
            micro_position = micro_direction = micro_free = zero
        matcher_aux = (
            float(self.config.loss.path_micro_weight) * micro_position
            + float(self.config.loss.path_micro_direction_weight) * micro_direction
            + float(self.config.loss.path_free_space_weight) * micro_free
        )
        coverage = (
            gt_coverage_loss(prediction, batch["pcd_full"].to(self.device), self.config.loss)
            if self.config.loss.gt_coverage_weight > 0
            else zero
        )
        generator = self._validation_generator(batch)
        if self.config.loss.dsm_weight > 0:
            dsm, dsm_output = self.dsm_loss(batch, generator=generator, return_output=True)
        else:
            dsm, dsm_output = zero, None
        if self.config.loss.rollout_reentry_weight > 0:
            reentry, reentry_details = self.reentry_loss(batch, return_details=True)
        else:
            reentry, reentry_details = zero, None
        total = (
            breakdown.total
            + teacher_breakdown.total
            + matcher_aux
            + self.config.loss.gt_coverage_weight * coverage
            + self.config.loss.rollout_reentry_weight * reentry
            + self.config.loss.dsm_weight * dsm
        )

        for name, value in breakdown.detached_scalars().items():
            self._accumulate_validation("val/loss_ctm_%s" % name, value, batch_size)
        for name, value in delta_statistics(breakdown.delta_prediction, breakdown.delta_target).items():
            self._accumulate_validation("val/%s" % name, value, batch_size)
        for name, value in teacher_breakdown.detached_scalars().items():
            self._accumulate_validation("val/loss_teacher_%s" % name, value, batch_size)
        self._accumulate_gap_validation(
            batch,
            prediction,
            direct_prediction,
            breakdown,
            dsm_output,
            reentry_details,
        )
        self._accumulate_validation("val/loss_gt_coverage", coverage, batch_size)
        if self.config.model.variant == "exact_path_recurrent":
            self._accumulate_validation("val/loss_matcher_micro_position", micro_position, batch_size)
            self._accumulate_validation("val/loss_matcher_micro_direction", micro_direction, batch_size)
            self._accumulate_validation("val/loss_matcher_free_space", micro_free, batch_size)
            self._accumulate_validation("val/loss_matcher_total", matcher_aux, batch_size)
        self._accumulate_validation("val/loss_reentry", reentry, batch_size)
        self._accumulate_validation("val/loss_dsm", dsm, batch_size)
        self._accumulate_validation("val/loss", total, batch_size)
        rollout_metrics, occupancy_totals = self._rollout_validation(batch)
        for name, value in rollout_metrics.items():
            self._accumulate_validation(name, value, batch_size)
        for name, value in occupancy_totals.items():
            self._accumulate_validation_total(name, value)
        self._validation_frame_count += batch_size
        seconds_per_frame = (time.monotonic() - frame_started) / batch_size
        self._validation_max_frame_seconds = max(
            self._validation_max_frame_seconds, seconds_per_frame
        )
        self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)
        self._capture_sparse_diagnostics = False
        for network in (self.student, self.target_student):
            if network is not None:
                network.record_match_distance = False
        return total

    def _accumulate_gap_validation(
        self,
        batch: dict,
        prediction: torch.Tensor,
        direct_prediction: torch.Tensor,
        breakdown: LossBreakdown,
        dsm_output: Optional[torch.Tensor],
        reentry_details: Optional[dict],
    ) -> None:
        gaps = self.batch_state_gap(batch, "state_t_idx", "state_s_idx")
        source = batch["x_t"].to(self.device)
        target = source + breakdown.delta_target
        teacher = batch["x_s_teacher"].to(self.device)
        for gap in torch.unique(gaps).tolist():
            mask = gaps == int(gap)
            count = int(mask.sum())
            prefix = "val/gap_%d" % int(gap)
            local = self.objective(source[mask], prediction[mask], target[mask])
            for name, value in local.detached_scalars().items():
                self._accumulate_validation("%s/loss_ctm_%s" % (prefix, name), value, count)
            for name, value in delta_statistics(local.delta_prediction, local.delta_target).items():
                self._accumulate_validation("%s/%s" % (prefix, name), value, count)
            with torch.enable_grad():
                ctm_probe = prediction[mask].detach().requires_grad_(True)
                probe_breakdown = self.objective(
                    source[mask].detach(), ctm_probe, target[mask].detach()
                )
                ctm_grad = output_gradient_norm(probe_breakdown.total, ctm_probe)
                teacher_probe = direct_prediction[mask].detach().requires_grad_(True)
                teacher_probe_breakdown = teacher_fidelity_loss(
                    source[mask].detach(), teacher_probe, teacher[mask].detach(), self.config.loss
                )
                teacher_grad = output_gradient_norm(
                    teacher_probe_breakdown.total, teacher_probe
                )
                ctm_component_grads = {
                    "align": output_gradient_norm(
                        self.config.loss.align_weight * probe_breakdown.align, ctm_probe
                    ),
                    "p2t": output_gradient_norm(
                        self.config.loss.pred_to_teacher_weight * probe_breakdown.pred_to_teacher,
                        ctm_probe,
                    ),
                    "t2p": output_gradient_norm(
                        self.config.loss.teacher_to_pred_weight * probe_breakdown.teacher_to_pred,
                        ctm_probe,
                    ),
                }
                teacher_component_grads = {
                    "align": output_gradient_norm(
                        self.config.loss.teacher_anchor_align_weight * teacher_probe_breakdown.align,
                        teacher_probe,
                    ),
                    "p2t": output_gradient_norm(
                        self.config.loss.teacher_anchor_pred_to_teacher_weight * teacher_probe_breakdown.pred_to_teacher,
                        teacher_probe,
                    ),
                    "t2p": output_gradient_norm(
                        self.config.loss.teacher_anchor_teacher_to_pred_weight * teacher_probe_breakdown.teacher_to_pred,
                        teacher_probe,
                    ),
                    "direction": output_gradient_norm(
                        self.config.loss.teacher_direction_weight * teacher_probe_breakdown.direction,
                        teacher_probe,
                    ),
                    "magnitude": output_gradient_norm(
                        self.config.loss.teacher_magnitude_weight * teacher_probe_breakdown.magnitude,
                        teacher_probe,
                    ),
                }
            self._accumulate_validation(prefix + "/grad_norm_ctm_output", ctm_grad, count)
            self._accumulate_validation(prefix + "/grad_norm_teacher_output", teacher_grad, count)
            for name, gradient_norm in ctm_component_grads.items():
                self._accumulate_validation(
                    "%s/grad_norm_%s_output" % (prefix, name),
                    gradient_norm,
                    count,
                )
            for name, gradient_norm in teacher_component_grads.items():
                self._accumulate_validation(
                    "%s/grad_norm_teacher_%s_output" % (prefix, name),
                    gradient_norm,
                    count,
                )

            if dsm_output is not None:
                with torch.enable_grad():
                    dsm_probe = dsm_output[mask].detach().requires_grad_(True)
                    dsm_local = F.mse_loss(dsm_probe, batch["pcd_full"].to(self.device)[mask])
                    dsm_grad = output_gradient_norm(
                        self.config.loss.dsm_weight * dsm_local, dsm_probe
                    )
                self._accumulate_validation(prefix + "/loss_dsm", dsm_local, count)
                self._accumulate_validation(
                    prefix + "/grad_norm_dsm_output",
                    dsm_grad,
                    count,
                )
            if reentry_details is not None:
                reentry_mask = reentry_details["mask"] & mask
                if bool(reentry_mask.any()):
                    selected = reentry_mask[reentry_details["mask"]]
                    with torch.enable_grad():
                        reentry_probe = reentry_details["prediction"][selected].detach().requires_grad_(True)
                        reentry_local = self.objective(
                            reentry_details["source"][selected].detach(),
                            reentry_probe,
                            reentry_details["teacher"][selected].detach(),
                        ).total
                        reentry_grad = output_gradient_norm(
                            self.config.loss.rollout_reentry_weight * reentry_local,
                            reentry_probe,
                        )
                    self._accumulate_validation(prefix + "/loss_reentry", reentry_local, int(selected.sum()))
                    self._accumulate_validation(
                        prefix + "/grad_norm_reentry_output",
                        reentry_grad,
                        int(selected.sum()),
                    )

    @torch.no_grad()
    def _rollout_validation(self, batch: dict) -> Tuple[Dict[str, float], Dict[str, int]]:
        trajectory_paths = [str(path) for path in batch["trajectory_path"]]
        metrics: Dict[str, float] = {}
        occupancy_totals: Dict[str, int] = {}
        states_by_frame = []
        timesteps_by_frame = []
        teachers = []
        sanitize_radius = resolve_sanitize_radius(self.legacy)
        for trajectory_path in trajectory_paths:
            states, timesteps = load_ctm_states_and_timesteps(
                trajectory_path,
                self.config.data.use_state_mmap,
                sanitize_radius=sanitize_radius,
                require_sanitized=self.config.data.state_sanitize_required,
            )
            states_by_frame.append(states)
            timesteps_by_frame.append(timesteps)
            teachers.append(
                load_ctm_final_raw(
                    trajectory_path,
                    self.config.data.use_state_mmap,
                    sanitize_radius=sanitize_radius,
                    require_sanitized=self.config.data.state_sanitize_required,
                )
            )
        ground_truths = batch["pcd_full"].cpu().numpy()
        metrics["val/teacher_gt_chamfer"] = float(
            np.mean(
                [
                    teacher_gt_chamfer(
                        teacher,
                        ground_truth,
                        self.config.data.max_range,
                        self.config.loss.nearest_neighbor_workers,
                    )
                    for teacher, ground_truth in zip(teachers, ground_truths)
                ]
            )
        )
        teacher_distance_stats = [
            directional_distance_statistics(
                teacher,
                ground_truth,
                self.config.data.max_range,
                self.config.loss.nearest_neighbor_workers,
            )
            for teacher, ground_truth in zip(teachers, ground_truths)
        ]
        for name in teacher_distance_stats[0]:
            metrics["val/teacher/" + name] = float(
                np.mean([value[name] for value in teacher_distance_stats])
            )
        metrics["val/teacher/pred_to_gt_chamfer"] = metrics[
            "val/teacher/pred_to_gt/mean"
        ]
        metrics["val/teacher/gt_to_pred_chamfer"] = metrics[
            "val/teacher/gt_to_pred/mean"
        ]
        for teacher, ground_truth in zip(teachers, ground_truths):
            for voxel_size, counts in voxel_occupancy_stats(
                teacher,
                ground_truth,
                self.config.data.max_range,
                DEFAULT_IOU_VOXEL_SIZES,
            ).items():
                prefix = "val/teacher/iou_%s" % voxel_size_label(voxel_size)
                for suffix, value in zip(
                    ("intersection", "union", "pred_occupied", "ref_occupied"), counts
                ):
                    occupancy_totals[prefix + "/" + suffix] = (
                        occupancy_totals.get(prefix + "/" + suffix, 0) + int(value)
                    )
        start = torch.from_numpy(
            np.stack([np.asarray(states[0], dtype=np.float32) for states in states_by_frame])
        ).to(self.device)
        rollout_batch = {
            "pcd_part": batch["pcd_part"].to(self.device),
            "mean": batch["mean"].to(self.device),
            "std": batch["std"].to(self.device),
            "trajectory_state_timesteps": torch.as_tensor(
                np.stack(
                    [
                        np.asarray(
                            [
                                timestep_for_state(timesteps, state_index)
                                for state_index in range(states.shape[0])
                            ],
                            dtype=np.int64,
                        )
                        for states, timesteps in zip(
                            states_by_frame, timesteps_by_frame
                        )
                    ]
                ),
                dtype=torch.long,
                device=self.device,
            ),
        }
        sources = validation_rollout_sources(
            self.config.eval.model_source,
            self.config.eval.compare_student_during_validation,
        )
        for source, metric_group in sources:
            metric_prefix = "val" if metric_group is None else "val/%s" % metric_group
            for steps in self.config.eval.compare_steps:
                schedules = [
                    trajectory_schedule(timesteps, states.shape[0], steps)[1]
                    for states, timesteps in zip(states_by_frame, timesteps_by_frame)
                ]
                schedule = schedules[0]
                if any(candidate != schedule for candidate in schedules[1:]):
                    raise ValueError(
                        "Validation batch contains incompatible trajectory schedules: %s"
                        % trajectory_paths
                    )

                def predict(value, t_index, s_index):
                    if source == "target":
                        return self.target_forward(value, t_index, s_index, rollout_batch)
                    return self.forward(value, t_index, s_index, rollout_batch)

                try:
                    predictions = rollout(start.clone(), schedule, predict).cpu().numpy()
                except Exception as error:
                    raise RuntimeError(
                        "Validation rollout failed for paths=%s source=%s steps=%d: %r"
                        % (trajectory_paths, source, steps, error)
                    ) from error
                finally:
                    self.sparse_runtime.cleanup(int(self.global_step), force_cuda=True)
                teacher_cd = float(
                    np.mean(
                        [
                            chamfer_distance(
                                prediction,
                                teacher,
                                self.config.data.max_range,
                                self.config.loss.nearest_neighbor_workers,
                            )
                            for prediction, teacher in zip(predictions, teachers)
                        ]
                    )
                )
                gt_cd = float(
                    np.mean(
                        [
                            chamfer_distance(
                                prediction,
                                ground_truth,
                                self.config.data.max_range,
                                self.config.loss.nearest_neighbor_workers,
                            )
                            for prediction, ground_truth in zip(predictions, ground_truths)
                        ]
                    )
                )
                metrics["%s/rollout_%d/teacher_chamfer" % (metric_prefix, steps)] = teacher_cd
                metrics["%s/rollout_%d/gt_chamfer" % (metric_prefix, steps)] = gt_cd
                if steps == self.config.eval.sample_steps:
                    metrics["%s/teacher_chamfer" % metric_prefix] = teacher_cd
                    metrics["%s/gt_chamfer" % metric_prefix] = gt_cd
                    alias = "val_gt_chamfer" if metric_group is None else "val_student_gt_chamfer"
                    metrics[alias] = gt_cd
                    distance_stats = [
                        directional_distance_statistics(
                            prediction,
                            ground_truth,
                            self.config.data.max_range,
                            self.config.loss.nearest_neighbor_workers,
                        )
                        for prediction, ground_truth in zip(predictions, ground_truths)
                    ]
                    for name in distance_stats[0]:
                        metrics["%s/%s" % (metric_prefix, name)] = float(
                            np.mean([value[name] for value in distance_stats])
                        )
                    metrics["%s/pred_to_gt_chamfer" % metric_prefix] = metrics[
                        "%s/pred_to_gt/mean" % metric_prefix
                    ]
                    metrics["%s/gt_to_pred_chamfer" % metric_prefix] = metrics[
                        "%s/gt_to_pred/mean" % metric_prefix
                    ]
                    distribution_stats = [
                        voxel_distribution_statistics(
                            prediction,
                            ground_truth,
                            self.config.data.max_range,
                            0.2,
                        )
                        for prediction, ground_truth in zip(predictions, ground_truths)
                    ]
                    for name in distribution_stats[0]:
                        metrics["%s/%s" % (metric_prefix, name)] = float(
                            np.mean([value[name] for value in distribution_stats])
                        )
                    if batch.get("geometry") is not None:
                        geometry_stats = []
                        for batch_index, prediction in enumerate(predictions):
                            geometry = {
                                name: value[batch_index].cpu().numpy()
                                for name, value in batch["geometry"].items()
                            }
                            geometry_stats.append(
                                geometry_statistics(
                                    prediction,
                                    geometry,
                                    self.config.loss.nearest_neighbor_workers,
                                )
                            )
                        for name in geometry_stats[0]:
                            metrics["%s/geometry/%s" % (metric_prefix, name)] = float(
                                np.mean([value[name] for value in geometry_stats])
                            )
                    for prediction, ground_truth in zip(predictions, ground_truths):
                        for voxel_size, counts in voxel_occupancy_stats(
                            prediction,
                            ground_truth,
                            self.config.data.max_range,
                            DEFAULT_IOU_VOXEL_SIZES,
                        ).items():
                            prefix = "%s/iou_%s" % (
                                metric_prefix,
                                voxel_size_label(voxel_size),
                            )
                            for suffix, value in zip(
                                ("intersection", "union", "pred_occupied", "ref_occupied"),
                                counts,
                            ):
                                occupancy_totals[prefix + "/" + suffix] = (
                                    occupancy_totals.get(prefix + "/" + suffix, 0) + int(value)
                                )
        return metrics, occupancy_totals

    def build_initial_state(self, partial: torch.Tensor) -> torch.Tensor:
        initial = partial.repeat(1, 10, 1)[:, : self.config.data.num_points]
        return initial + torch.randn_like(initial)

    def sampling_schedule(self, steps: int) -> torch.Tensor:
        states = torch.linspace(
            0,
            self.config.sampler.teacher_steps,
            int(steps) + 1,
            device=self.device,
        ).round().long()
        timesteps = torch.linspace(
            self.config.sampler.train_timesteps - 1,
            0,
            self.config.sampler.teacher_steps + 1,
            device=self.device,
        ).round().long()
        return timesteps[states]

    @torch.no_grad()
    def sample(self, partial: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, steps: Optional[int] = None):
        value = self.build_initial_state(partial)
        schedule = self.sampling_schedule(steps or self.config.eval.sample_steps).tolist()
        batch = {"pcd_part": partial, "mean": mean, "std": std}
        return rollout(value, schedule, lambda x, t, s: self.forward(x, t, s, batch))

    def lr_factor(self, epoch: int) -> float:
        config = self.config.trainer
        if config.lr_schedule == "none":
            return 1.0
        if config.lr_schedule == "step":
            return float(config.lr_gamma ** (max(int(epoch), 0) // max(config.lr_step_epochs, 1)))
        start = int(config.max_epochs * config.lr_decay_start_fraction)
        if epoch < start:
            return 1.0
        progress = min(max((epoch - start) / max(config.max_epochs - start, 1), 0.0), 1.0)
        if config.lr_schedule == "linear":
            return float(1.0 - (1.0 - config.lr_min_factor) * progress)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return float(config.lr_min_factor + (1.0 - config.lr_min_factor) * cosine)

    def on_train_epoch_end(self) -> None:
        scheduler = self.lr_schedulers()
        if scheduler is not None:
            scheduler.step()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            [parameter for parameter in self.parameters() if parameter.requires_grad],
            lr=self.config.trainer.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=self.config.trainer.weight_decay,
        )
        if self.config.trainer.lr_schedule == "none":
            return optimizer
        scheduler = LambdaLR(optimizer, lr_lambda=self.lr_factor)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
