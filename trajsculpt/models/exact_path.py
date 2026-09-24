from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from pykeops.torch import LazyTensor
from torch.utils.checkpoint import checkpoint


@dataclass
class ExactPathAux:
    query_coordinates: torch.Tensor
    initial_positions: torch.Tensor
    micro_positions: torch.Tensor
    micro_deltas: torch.Tensor
    micro_lengths: torch.Tensor
    query_batch: torch.Tensor
    router_weights: torch.Tensor
    selection_entropy: torch.Tensor


class FixedRayRouter(nn.Module):
    """Sensor-frame soft surface/free/occluded/unknown routing."""

    def __init__(
        self,
        height: int = 64,
        width: int = 2048,
        fov_up: float = 3.0,
        fov_down: float = -25.0,
        surface_margin: float = 0.30,
        softness: float = 0.10,
        enabled: bool = True,
    ):
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.fov_up = float(fov_up) * torch.pi / 180.0
        self.fov_down = float(fov_down) * torch.pi / 180.0
        self.surface_margin = float(surface_margin)
        self.softness = float(softness)
        self.enabled = bool(enabled)

    def build(self, partial: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, _ = partial.shape
        radius = torch.linalg.vector_norm(partial, dim=-1).clamp_min(1e-6)
        yaw = torch.atan2(partial[..., 1], partial[..., 0])
        pitch = torch.asin((partial[..., 2] / radius).clamp(-1.0, 1.0))
        col = torch.floor(0.5 * (1.0 - yaw / torch.pi) * self.width).long()
        row = torch.floor(
            (1.0 - (pitch - self.fov_down) / max(self.fov_up - self.fov_down, 1e-6))
            * self.height
        ).long()
        valid_point = (
            (row >= 0) & (row < self.height) & (col >= 0) & (col < self.width) & (radius > 1e-4)
        )
        flat_size = self.height * self.width
        ranges = partial.new_full((batch, flat_size), float("inf"))
        for batch_index in range(batch):
            mask = valid_point[batch_index]
            if not bool(mask.any()):
                continue
            index = row[batch_index, mask] * self.width + col[batch_index, mask]
            ranges[batch_index].scatter_reduce_(
                0, index, radius[batch_index, mask], reduce="amin", include_self=True
            )
        valid = torch.isfinite(ranges)
        return ranges, valid

    def forward(
        self,
        query: torch.Tensor,
        query_batch: torch.Tensor,
        ranges: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.enabled:
            weights = query.new_zeros((query.shape[0], 4))
            weights[:, 0] = 1.0
            return weights, query.new_zeros(query.shape)
        radius = torch.linalg.vector_norm(query, dim=-1).clamp_min(1e-6)
        yaw = torch.atan2(query[:, 1], query[:, 0])
        pitch = torch.asin((query[:, 2] / radius).clamp(-1.0, 1.0))
        col = torch.floor(0.5 * (1.0 - yaw / torch.pi) * self.width).long().clamp(0, self.width - 1)
        row = torch.floor(
            (1.0 - (pitch - self.fov_down) / max(self.fov_up - self.fov_down, 1e-6))
            * self.height
        ).long().clamp(0, self.height - 1)
        index = row * self.width + col
        observed = ranges[query_batch, index]
        ray_valid = valid[query_batch, index]
        safe_observed = torch.where(ray_valid, observed, radius)
        difference = radius - safe_observed
        free = torch.sigmoid((-difference - self.surface_margin) / self.softness) * ray_valid.float()
        occluded = torch.sigmoid((difference - self.surface_margin) / self.softness) * ray_valid.float()
        surface = (1.0 - free) * (1.0 - occluded) * ray_valid.float()
        unknown = (~ray_valid).float()
        weights = torch.stack((surface, free, occluded, unknown), dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        direction = query / radius[:, None]
        free_push = (safe_observed - radius).clamp(0.0, 2.0)[:, None] * direction
        return weights, free_push


def _batch_mean(features: torch.Tensor, coordinates: torch.Tensor, batch_size: int) -> torch.Tensor:
    result = features.new_zeros((batch_size, features.shape[-1]))
    for batch_index in range(batch_size):
        mask = coordinates[:, 0].long() == batch_index
        if bool(mask.any()):
            result[batch_index] = features[mask].mean(dim=0)
    return result


def _sparse_world_coordinates(
    sparse,
    metric_scale: float,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Recover the coordinate frame used to train exact-matcher checkpoints."""
    batch = sparse.C[:, 0].long()
    normalized = sparse.C[:, 1:].to(sparse.F.dtype) * float(metric_scale)
    batch_mean = mean.to(device=normalized.device, dtype=normalized.dtype)[batch]
    batch_std = std.to(device=normalized.device, dtype=normalized.dtype)[batch]
    return normalized * batch_std + batch_mean


class ExactStepMatcher(nn.Module):
    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        hidden_dim: int,
        pair_dim: int,
        candidate_k: int,
        metric_scale: float,
        step_limit: float,
        router: FixedRayRouter,
    ):
        super().__init__()
        self.candidate_k = int(candidate_k)
        self.metric_scale = float(metric_scale)
        self.step_limit = float(step_limit)
        self.router = router
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.key_proj = nn.Linear(key_dim, hidden_dim)
        self.global_proj = nn.Linear(key_dim, hidden_dim)
        pair_input = hidden_dim * 2 + 3 + 1 + 4 + 3 + 4
        self.pair = nn.Sequential(
            nn.Linear(pair_input, pair_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(pair_dim, pair_dim),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.proposal = nn.Linear(pair_dim, 3)
        self.score = nn.Linear(pair_dim, 1)
        self.global_step = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 4 + 4, hidden_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(hidden_dim, 3),
        )
        self.update = nn.GRUCell(pair_dim + 3 + 4, hidden_dim)
        self.context = nn.Linear(hidden_dim + 3, query_dim)

    @staticmethod
    def _time_features(current, following, terminal, progress, dtype):
        return torch.stack((current, following, terminal, progress), dim=-1).to(dtype=dtype) / 1000.0

    def _recurrent_update(
        self,
        local_position: torch.Tensor,
        local_hidden: torch.Tensor,
        local_key_features: torch.Tensor,
        local_global_feature: torch.Tensor,
        local_key_position: torch.Tensor,
        local_query_batch: torch.Tensor,
        local_time_features: torch.Tensor,
        ranges: torch.Tensor,
        ray_valid: torch.Tensor,
        candidate_count: int,
    ):
        """One checkpoint-safe recurrent update with no loop-variable captures."""
        q_lazy = LazyTensor(local_position[:, None, :])
        k_lazy = LazyTensor(local_key_position[None, :, :])
        nearest_local = ((q_lazy - k_lazy) ** 2).sum(-1).argKmin(
            int(candidate_count), dim=1
        )
        candidate_position = local_key_position[nearest_local]
        relative = candidate_position - local_position[:, None, :]
        distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
        router_weights, free_push = self.router(
            local_position, local_query_batch, ranges, ray_valid
        )
        candidate_hidden = local_key_features[nearest_local]
        pair_input = torch.cat(
            (
                local_hidden[:, None, :].expand(-1, int(candidate_count), -1),
                candidate_hidden,
                relative,
                distance,
                router_weights[:, None, :].expand(-1, int(candidate_count), -1),
                free_push[:, None, :].expand(-1, int(candidate_count), -1),
                local_time_features[:, None, :].expand(-1, int(candidate_count), -1),
            ),
            dim=-1,
        )
        pair = self.pair(pair_input)
        proposals = self.proposal(pair)
        logits = self.score(pair).squeeze(-1)
        soft = torch.softmax(logits / 0.5, dim=-1)
        hard = torch.zeros_like(soft).scatter_(
            1, logits.argmax(dim=-1, keepdim=True), 1.0
        )
        selection = hard + soft - soft.detach()
        local_delta = (selection[..., None] * proposals).sum(dim=1)
        selected_pair = (selection[..., None] * pair).sum(dim=1)
        global_input = torch.cat(
            (
                local_hidden,
                local_global_feature.expand_as(local_hidden),
                router_weights,
                local_time_features,
            ),
            dim=-1,
        )
        global_delta = self.global_step(global_input)
        local_gate = router_weights[:, 0] + router_weights[:, 1]
        delta = global_delta + local_gate[:, None] * local_delta
        delta = self.step_limit * torch.tanh(delta / self.step_limit)
        updated_hidden = self.update(
            torch.cat((selected_pair, delta, router_weights), dim=-1),
            local_hidden,
        )
        entropy = -(soft * soft.clamp_min(1e-8).log()).sum(dim=-1)
        return delta, updated_hidden, router_weights, entropy

    def forward(
        self,
        query_sparse,
        key_sparse,
        partial: torch.Tensor,
        micro_timesteps: torch.Tensor,
        micro_lengths: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> tuple[torch.Tensor, ExactPathAux]:
        batch_size = int(partial.shape[0])
        query_batch = query_sparse.C[:, 0].long()
        key_batch = key_sparse.C[:, 0].long()
        initial = _sparse_world_coordinates(
            query_sparse, self.metric_scale, mean, std
        )
        positions = initial.clone()
        hidden = self.query_proj(query_sparse.F)
        key_features = self.key_proj(key_sparse.F)
        key_world = _sparse_world_coordinates(
            key_sparse, self.metric_scale, mean, std
        )
        global_features = self.global_proj(
            _batch_mean(key_sparse.F, key_sparse.C, batch_size)
        )
        ranges, ray_valid = self.router.build(partial)
        maximum = int(micro_lengths.max().item()) if micro_lengths.numel() else 0
        path_positions = []
        path_deltas = []
        router_values = []
        entropy_values = []

        for step in range(maximum):
            step_delta = positions.new_zeros(positions.shape)
            step_entropy = positions.new_zeros((positions.shape[0],))
            step_router = positions.new_zeros((positions.shape[0], 4))
            next_hidden = hidden.clone()
            for batch_index in range(batch_size):
                if step >= int(micro_lengths[batch_index].item()):
                    continue
                q_index = torch.nonzero(query_batch == batch_index, as_tuple=False).flatten()
                k_index = torch.nonzero(key_batch == batch_index, as_tuple=False).flatten()
                if q_index.numel() == 0 or k_index.numel() == 0:
                    continue
                q_position = positions[q_index]
                k_position = key_world[k_index]
                k_count = min(self.candidate_k, int(k_index.numel()))
                current = micro_timesteps[batch_index, step].expand(q_index.numel())
                following = micro_timesteps[batch_index, step + 1].expand(q_index.numel())
                terminal = micro_timesteps[batch_index, int(micro_lengths[batch_index].item())].expand(q_index.numel())
                progress = current.new_full(current.shape, float(step) / max(float(micro_lengths[batch_index].item()), 1.0))
                time_features = self._time_features(current, following, terminal, progress, hidden.dtype)
                q_hidden = hidden[q_index]
                update_inputs = (
                    q_position,
                    q_hidden,
                    key_features[k_index],
                    global_features[batch_index],
                    k_position,
                    query_batch[q_index],
                    time_features,
                    ranges,
                    ray_valid,
                    k_count,
                )
                if self.training and torch.is_grad_enabled():
                    delta, updated_hidden, router_weights, entropy = checkpoint(
                        self._recurrent_update, *update_inputs, use_reentrant=False
                    )
                else:
                    delta, updated_hidden, router_weights, entropy = self._recurrent_update(
                        *update_inputs
                    )
                step_delta[q_index] = delta
                step_router[q_index] = router_weights
                step_entropy[q_index] = entropy
                next_hidden[q_index] = updated_hidden
            hidden = next_hidden
            positions = positions + step_delta
            path_positions.append(positions)
            path_deltas.append(step_delta)
            router_values.append(step_router)
            entropy_values.append(step_entropy)

        if path_positions:
            stacked_positions = torch.stack(path_positions, dim=1)
            stacked_deltas = torch.stack(path_deltas, dim=1)
            stacked_router = torch.stack(router_values, dim=1)
            entropy = torch.stack(entropy_values, dim=1)
        else:
            stacked_positions = positions[:, None, :][:, :0]
            stacked_deltas = positions[:, None, :][:, :0]
            stacked_router = positions.new_zeros((positions.shape[0], 0, 4))
            entropy = positions.new_zeros((positions.shape[0], 0))
        total_flow = positions - initial
        context = self.context(torch.cat((hidden, total_flow), dim=-1))
        aux = ExactPathAux(
            query_coordinates=query_sparse.C,
            initial_positions=initial,
            micro_positions=stacked_positions,
            micro_deltas=stacked_deltas,
            micro_lengths=micro_lengths,
            query_batch=query_batch,
            router_weights=stacked_router,
            selection_entropy=entropy,
        )
        return context, aux


class EndpointFineMatcher(nn.Module):
    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        pair_dim: int,
        candidate_k: int,
        metric_scale: float,
        correction_limit: float,
        router: FixedRayRouter,
    ):
        super().__init__()
        self.candidate_k = int(candidate_k)
        self.metric_scale = float(metric_scale)
        self.correction_limit = float(correction_limit)
        self.router = router
        self.key_proj = nn.Linear(key_dim, query_dim)
        self.pair = nn.Sequential(
            nn.Linear(query_dim * 2 + 3 + 1 + 4, pair_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(pair_dim, pair_dim),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.score = nn.Linear(pair_dim, 1)
        self.correction = nn.Linear(pair_dim, 3)

    def forward(self, query_sparse, key_sparse, partial, base_delta, mean, std):
        query_batch = query_sparse.C[:, 0].long()
        key_batch = key_sparse.C[:, 0].long()
        initial = _sparse_world_coordinates(
            query_sparse, self.metric_scale, mean, std
        )
        provisional = initial + base_delta
        ranges, ray_valid = self.router.build(partial)
        result = base_delta.new_zeros(base_delta.shape)
        for batch_index in range(int(partial.shape[0])):
            q_index = torch.nonzero(query_batch == batch_index, as_tuple=False).flatten()
            k_index = torch.nonzero(key_batch == batch_index, as_tuple=False).flatten()
            if q_index.numel() == 0 or k_index.numel() == 0:
                continue
            q_position = provisional[q_index]
            key_world = _sparse_world_coordinates(
                key_sparse, self.metric_scale, mean, std
            )
            k_position = key_world[k_index]
            k_count = min(self.candidate_k, int(k_index.numel()))
            q_lazy = LazyTensor(q_position[:, None, :])
            k_lazy = LazyTensor(k_position[None, :, :])
            nearest_local = ((q_lazy - k_lazy) ** 2).sum(-1).argKmin(k_count, dim=1)
            nearest = k_index[nearest_local]
            candidate_position = key_world[nearest]
            relative = candidate_position - q_position[:, None, :]
            distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
            router_weights, _ = self.router(q_position, query_batch[q_index], ranges, ray_valid)
            candidate_feature = self.key_proj(key_sparse.F[nearest])
            pair = self.pair(
                torch.cat(
                    (
                        query_sparse.F[q_index, None, :].expand(-1, k_count, -1),
                        candidate_feature,
                        relative,
                        distance,
                        router_weights[:, None, :].expand(-1, k_count, -1),
                    ),
                    dim=-1,
                )
            )
            logits = self.score(pair).squeeze(-1)
            soft = torch.softmax(logits / 0.5, dim=-1)
            hard = torch.zeros_like(soft).scatter_(1, logits.argmax(dim=-1, keepdim=True), 1.0)
            selection = hard + soft - soft.detach()
            correction = (selection[..., None] * self.correction(pair)).sum(dim=1)
            local_gate = router_weights[:, 0] + router_weights[:, 1]
            correction = local_gate[:, None] * correction
            result[q_index] = self.correction_limit * torch.tanh(
                correction / self.correction_limit
            )
        return result
