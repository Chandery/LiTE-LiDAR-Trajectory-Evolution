from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np
import torch


def timestep_for_state(timesteps: np.ndarray, state_index: int) -> int:
    if state_index >= len(timesteps):
        return 0
    return int(timesteps[state_index])


def trajectory_schedule(timesteps: np.ndarray, state_count: int, steps: int) -> Tuple[List[int], List[int]]:
    raw = np.rint(np.linspace(0, state_count - 1, int(steps) + 1)).astype(np.int64).tolist()
    states = []
    for index in raw:
        if not states or int(index) != states[-1]:
            states.append(int(index))
    return states, [timestep_for_state(timesteps, index) for index in states]


@torch.no_grad()
def rollout(
    start: torch.Tensor,
    schedule: List[int],
    predict_transition_delta: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    value = start
    for t_value, s_value in zip(schedule[:-1], schedule[1:]):
        t_index = torch.full((value.shape[0],), int(t_value), dtype=torch.long, device=value.device)
        s_index = torch.full((value.shape[0],), int(s_value), dtype=torch.long, device=value.device)
        value = value + predict_transition_delta(value, t_index, s_index)
    return value
