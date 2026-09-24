from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


@dataclass
class CTMOutput:
    """The shared inner-denoiser and outer-transition views of one raw prediction."""

    raw_delta: torch.Tensor
    denoised: torch.Tensor
    transition: torch.Tensor
    transition_delta: torch.Tensor
    path_aux: Optional[object] = None


class LiDiffNoiseSchedule(nn.Module):
    """LiDiff's linear DDPM schedule expressed as point perturbation standard deviations."""

    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 3.5e-5,
        beta_end: float = 7.0e-3,
        schedule: str = "lidiff_linear",
    ):
        super().__init__()
        self.schedule = schedule
        if schedule not in {"lidiff_linear", "lidpm_truncated_linear"}:
            raise ValueError("Unsupported linear noise schedule: %s" % schedule)
        if int(timesteps) < 2:
            raise ValueError("diffusion_timesteps must be at least 2")
        if not 0.0 < float(beta_start) < float(beta_end) < 1.0:
            raise ValueError("Expected 0 < beta_start < beta_end < 1")

        if schedule == "lidpm_truncated_linear":
            full_betas = torch.linspace(float(beta_start), 0.007, 1000, dtype=torch.float64)
            beta_end = float(full_betas[int(timesteps)].item())
        betas = torch.linspace(float(beta_start), float(beta_end), int(timesteps), dtype=torch.float64)
        alpha_bar = torch.cumprod(1.0 - betas, dim=0)
        alphas = torch.sqrt(alpha_bar).to(torch.float32)
        sigmas = torch.sqrt((1.0 - alpha_bar).clamp_min(0.0)).to(torch.float32)
        # Cached trajectory state `0` is the clean terminal state produced after
        # the last LiDiff scheduler step, not a newly sampled q(x_0 | clean).
        sigmas[0] = 0.0
        alphas[0] = 1.0
        self.register_buffer("alphas", alphas, persistent=False)
        self.register_buffer("sigmas", sigmas, persistent=False)

    @property
    def timesteps(self) -> int:
        return int(self.sigmas.numel())

    def _validate_indices(self, indices: torch.Tensor, name: str) -> torch.Tensor:
        indices = indices.long()
        if indices.ndim != 1:
            raise ValueError("%s indices must have shape (batch,)" % name)
        if bool((indices < 0).any()) or bool((indices >= self.timesteps).any()):
            raise ValueError("%s indices are outside [0, %d)" % (name, self.timesteps))
        return indices

    def noise_level(self, indices: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        indices = self._validate_indices(indices, "diffusion")
        return self.sigmas[indices].to(dtype=dtype)

    def alpha_level(self, indices: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        indices = self._validate_indices(indices, "diffusion")
        return self.alphas[indices].to(dtype=dtype)

    def transition_ratio(
        self,
        t_index: torch.Tensor,
        s_index: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        t_index = self._validate_indices(t_index, "t")
        s_index = self._validate_indices(s_index, "s")
        if t_index.shape != s_index.shape:
            raise ValueError("t and s indices must have the same shape")
        if bool((s_index > t_index).any()):
            raise ValueError("CTM transitions require s <= t in diffusion time")

        sigma_t = self.noise_level(t_index, dtype=dtype)
        sigma_s = self.noise_level(s_index, dtype=dtype)
        same = t_index == s_index
        ratio = torch.where(
            same,
            torch.ones_like(sigma_t),
            sigma_s / sigma_t.clamp_min(torch.finfo(dtype).eps),
        )
        return ratio.clamp(0.0, 1.0)

    def parameterize(
        self,
        points: torch.Tensor,
        raw_delta: torch.Tensor,
        t_index: torch.Tensor,
        s_index: torch.Tensor,
    ) -> CTMOutput:
        if points.shape != raw_delta.shape:
            raise ValueError("points and raw_delta must have identical shapes")
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("CTM point tensors must have shape (batch, points, 3)")

        denoised = points + raw_delta
        self.transition_ratio(t_index, s_index, points.dtype)
        sigma_t = self.noise_level(t_index, points.dtype)[:, None, None]
        sigma_s = self.noise_level(s_index, points.dtype)[:, None, None]
        if self.schedule == "lidiff_linear":
            ratio = sigma_s / sigma_t.clamp_min(torch.finfo(points.dtype).eps)
            transition = ratio * points + (1.0 - ratio) * denoised
        else:
            alpha_t = self.alpha_level(t_index, points.dtype)[:, None, None]
            alpha_s = self.alpha_level(s_index, points.dtype)[:, None, None]
            eps_hat = torch.where(
                sigma_t > torch.finfo(points.dtype).eps,
                (points - alpha_t * denoised) / sigma_t.clamp_min(torch.finfo(points.dtype).eps),
                torch.zeros_like(points),
            )
            transition = alpha_s * denoised + sigma_s * eps_hat
        same = (t_index == s_index)[:, None, None]
        # Make the CTM boundary bit-exact instead of relying on floating-point
        # cancellation in the Euler outer parametrization.
        transition = torch.where(same, points, transition)
        return CTMOutput(
            raw_delta=raw_delta,
            denoised=denoised,
            transition=transition,
            transition_delta=transition - points,
        )
