from __future__ import annotations

from dataclasses import dataclass
from os import environ

import numpy as np


def rollout_state_schedule(teacher_steps: int, sample_steps: int) -> list[int]:
    sample_steps = max(1, int(sample_steps))
    raw_indices = np.rint(np.linspace(0, int(teacher_steps), sample_steps + 1)).astype(np.int64).tolist()
    state_indices: list[int] = []
    for state_idx in raw_indices:
        if not state_indices or int(state_idx) != state_indices[-1]:
            state_indices.append(int(state_idx))
    return state_indices


def weighted_int(low: int, high: int, power: float) -> int:
    if high < low:
        raise ValueError(f"Invalid integer sampling range: {low}..{high}")
    values = np.arange(low, high + 1, dtype=np.int64)
    weights = values.astype(np.float64) ** float(power)
    weights = weights / weights.sum()
    return int(np.random.choice(values, p=weights))


def empty_triplet_meta(sampler_name: str, t_idx: int, tdt_idx: int, s_idx: int) -> dict:
    gap = int(s_idx - t_idx)
    suffix_r = int(s_idx - tdt_idx)
    return {
        "sampler_name": sampler_name,
        "tau": 1.0,
        "gap": gap,
        "max_gap": gap,
        "suffix_r": suffix_r,
        "target_count": 0.0,
        "seen_count": 0.0,
    }


class FixedTripletSampler:
    name = "fixed"

    def __init__(self, fixed_triplet: tuple[int, int, int]):
        self.fixed_triplet = tuple(int(value) for value in fixed_triplet)

    def sample(self, n_states: int, sample_index: int | None = None) -> tuple[int, int, int, dict]:
        if n_states < 2:
            raise ValueError("CTM trajectory must contain at least two states.")
        t_idx, tdt_idx, s_idx = self.fixed_triplet
        t_idx = max(0, min(int(t_idx), n_states - 2))
        tdt_idx = max(t_idx + 1, min(int(tdt_idx), n_states - 1))
        s_idx = max(tdt_idx, min(int(s_idx), n_states - 1))
        return t_idx, tdt_idx, s_idx, empty_triplet_meta(self.name, t_idx, tdt_idx, s_idx)


@dataclass
class CTMRandomTripletSampler:
    teacher_steps: int
    dt_max: int
    dt_strategy: str = "weighted"
    dt_weight_power: float = 1.0
    s_strategy: str = "uniform"

    name = "ctm_random"

    def sample_dt(self) -> int:
        max_dt = max(1, min(int(self.dt_max), int(self.teacher_steps)))
        if self.dt_strategy == "uniform":
            return int(np.random.randint(1, max_dt + 1))
        if self.dt_strategy == "weighted":
            return weighted_int(1, max_dt, self.dt_weight_power)
        if self.dt_strategy == "fixed":
            return max_dt
        raise ValueError(f"Unknown CTM random dt strategy: {self.dt_strategy}")

    def sample(self, n_states: int, sample_index: int | None = None) -> tuple[int, int, int, dict]:
        if n_states < 2:
            raise ValueError("CTM trajectory must contain at least two states.")
        teacher_steps = n_states - 1
        if teacher_steps != int(self.teacher_steps):
            raise ValueError(
                f"Trajectory has {teacher_steps} teacher steps, "
                f"but sampler was configured for {self.teacher_steps}."
            )

        dt = self.sample_dt()
        t_idx = int(np.random.randint(0, teacher_steps - dt + 1))
        tdt_idx = t_idx + dt

        if self.s_strategy == "smallest":
            s_idx = teacher_steps
        elif self.s_strategy == "uniform":
            s_idx = int(np.random.randint(tdt_idx, teacher_steps + 1))
        else:
            raise ValueError(f"Unknown CTM random s strategy: {self.s_strategy}")

        meta = empty_triplet_meta(self.name, t_idx, tdt_idx, s_idx)
        meta["max_gap"] = teacher_steps
        meta["dt"] = dt
        return t_idx, tdt_idx, s_idx, meta


@dataclass
class RolloutAnchorTripletSampler:
    eval_sample_steps: list[int]
    rollout_anchor_prob: float
    teacher_dt_max: int
    teacher_dt_weight_power: float

    name = "rollout_anchor"

    def rollout_pairs(self, teacher_steps: int) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        for sample_steps in self.eval_sample_steps:
            schedule = rollout_state_schedule(teacher_steps, sample_steps)
            pairs.extend((int(t_idx), int(s_idx)) for t_idx, s_idx in zip(schedule[:-1], schedule[1:]) if s_idx > t_idx)
        return pairs

    def sample(self, n_states: int, sample_index: int | None = None) -> tuple[int, int, int, dict]:
        if n_states < 2:
            raise ValueError("CTM trajectory must contain at least two states.")
        teacher_steps = n_states - 1
        rollout_pairs = self.rollout_pairs(teacher_steps)
        is_anchor = bool(rollout_pairs and np.random.rand() < self.rollout_anchor_prob)
        if is_anchor:
            t_idx, s_idx = rollout_pairs[int(np.random.randint(0, len(rollout_pairs)))]
            gap = s_idx - t_idx
            dt = weighted_int(1, min(self.teacher_dt_max, gap), self.teacher_dt_weight_power)
            tdt_idx = t_idx + dt
        else:
            dt = weighted_int(1, min(self.teacher_dt_max, teacher_steps), self.teacher_dt_weight_power)
            t_idx = int(np.random.randint(0, n_states - dt))
            tdt_idx = t_idx + dt
            s_idx = int(np.random.randint(tdt_idx, n_states))
        meta = empty_triplet_meta(self.name, t_idx, tdt_idx, s_idx)
        meta["is_rollout_anchor"] = is_anchor
        return t_idx, tdt_idx, s_idx, meta


@dataclass
class ValidationIntervalTripletSampler:
    gaps: list[int] | None = None
    tdt_mode: str = "end"

    name = "validation_interval"

    def sample(self, n_states: int, sample_index: int | None = None) -> tuple[int, int, int, dict]:
        if n_states < 2:
            raise ValueError("CTM trajectory must contain at least two states.")
        teacher_steps = n_states - 1
        gaps = self.gaps or list(range(1, teacher_steps + 1))
        gaps = [max(1, min(int(gap), teacher_steps)) for gap in gaps]
        sample_index = int(sample_index or 0)
        gap = gaps[sample_index % len(gaps)]
        cycle = sample_index // len(gaps)
        max_start = teacher_steps - gap
        t_idx = int(cycle % (max_start + 1)) if max_start > 0 else 0
        s_idx = t_idx + gap
        if self.tdt_mode == "mid":
            tdt_idx = t_idx + max(1, gap // 2)
        elif self.tdt_mode == "next":
            tdt_idx = t_idx + 1
        else:
            tdt_idx = s_idx
        tdt_idx = max(t_idx + 1, min(int(tdt_idx), s_idx))
        meta = empty_triplet_meta(self.name, t_idx, tdt_idx, s_idx)
        meta["max_gap"] = teacher_steps
        return t_idx, tdt_idx, s_idx, meta


@dataclass
class DirectPathTripletSampler:
    """Aligned deterministic-path pairs for D0, D1, and D2."""

    stage: str
    local_gaps: list[int]
    deployment_probability: float = 0.8

    @property
    def name(self) -> str:
        return "direct_" + self.stage

    def _local_pair(self, teacher_steps: int) -> tuple[int, int]:
        valid = [int(gap) for gap in self.local_gaps if 1 <= int(gap) <= teacher_steps]
        if not valid:
            raise ValueError("No direct-path local gap fits this trajectory")
        gap = valid[int(np.random.randint(0, len(valid)))]
        start = int(np.random.randint(0, teacher_steps - gap + 1))
        return start, start + gap

    @staticmethod
    def _deployment_pairs(teacher_steps: int) -> list[tuple[int, int]]:
        schedule = rollout_state_schedule(teacher_steps, 4)
        return list(zip(schedule[:-1], schedule[1:]))

    def sample(self, n_states: int, sample_index: int | None = None) -> tuple[int, int, int, dict]:
        if n_states < 2:
            raise ValueError("CTM trajectory must contain at least two states.")
        teacher_steps = n_states - 1
        if self.stage == "local":
            t_idx, s_idx = self._local_pair(teacher_steps)
            is_deployment = False
        elif self.stage == "mixed":
            is_deployment = bool(np.random.rand() < float(self.deployment_probability))
            if is_deployment:
                pairs = self._deployment_pairs(teacher_steps)
                t_idx, s_idx = pairs[int(np.random.randint(0, len(pairs)))]
            else:
                t_idx, s_idx = self._local_pair(teacher_steps)
        elif self.stage == "on_policy":
            pairs = self._deployment_pairs(teacher_steps)
            t_idx, s_idx = pairs[int(np.random.randint(0, len(pairs)))]
            is_deployment = True
        else:
            raise ValueError("Unknown direct-path sampler stage: %s" % self.stage)
        meta = empty_triplet_meta(self.name, t_idx, s_idx, s_idx)
        meta["is_deployment"] = is_deployment
        meta["on_policy"] = self.stage == "on_policy"
        return t_idx, s_idx, s_idx, meta


@dataclass
class DirectPathValidationSampler:
    gaps: list[int]

    name = "direct_validation"

    def sample(self, n_states: int, sample_index: int | None = None) -> tuple[int, int, int, dict]:
        teacher_steps = n_states - 1
        valid = [max(1, min(int(gap), teacher_steps)) for gap in self.gaps]
        sample_index = int(sample_index or 0)
        gap = valid[sample_index % len(valid)]
        cycle = sample_index // len(valid)
        max_start = teacher_steps - gap
        if max_start > 0:
            # Low-discrepancy coverage of early, middle, and late path locations
            # even when validation contains only four frames per gap.
            fraction = (cycle * 0.6180339887498949) % 1.0
            t_idx = int(round(fraction * max_start))
        else:
            t_idx = 0
        s_idx = t_idx + gap
        meta = empty_triplet_meta(self.name, t_idx, s_idx, s_idx)
        return t_idx, s_idx, s_idx, meta


class IntervalCurriculumTripletSampler:
    name = "interval_curriculum"

    def __init__(
        self,
        teacher_steps: int,
        total_samples: int,
        total_epochs: int | None = None,
        tau_mode: str = "epoch",
        alpha: float = 0.5,
        delta: float = 0.02,
        rho: float = 1.5,
        eta0: float = 2.0,
        full_tau: float = 0.5,
    ):
        if teacher_steps < 1:
            raise ValueError("teacher_steps must be >= 1")
        self.teacher_steps = int(teacher_steps)
        self.total_samples = max(1, int(total_samples))
        self.total_epochs = max(1, int(total_epochs or 1))
        self.tau_mode = str(tau_mode)
        if self.tau_mode not in {"epoch", "sample"}:
            raise ValueError(f"Unsupported curriculum_tau_mode={self.tau_mode!r}; use epoch or sample")
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.rho = float(rho)
        self.eta0 = float(eta0)
        self.full_tau = min(max(float(full_tau), 1e-6), 1.0)

        gaps = np.arange(1, self.teacher_steps + 1, dtype=np.float64)
        weights = gaps ** self.alpha
        self.q = weights / weights.sum()
        self.cdf = np.cumsum(self.q)
        self.target_counts = self.total_samples * self.q

        self._seen_total = 0
        self._seen_counts = np.zeros(self.teacher_steps + 1, dtype=np.float64)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = max(0, int(epoch))

    def tau(self, seen_total: int) -> float:
        if self.tau_mode == "epoch":
            if self.total_epochs <= 1:
                return 1.0
            return min(max(float(self._epoch) / float(self.total_epochs - 1), 0.0), 1.0)
        return min(max(float(seen_total) / float(self.total_samples), 0.0), 1.0)

    def max_gap(self, tau: float) -> int:
        curriculum_tau = min(max(float(tau) / self.full_tau, 0.0), 1.0)
        ratio = min(1.0, self.delta + (1.0 - self.delta) * (curriculum_tau ** self.rho))
        return int(np.searchsorted(self.cdf, ratio, side="left") + 1)

    def suffix_weights(self, gap: int, tau: float) -> np.ndarray:
        eta = self.eta0 * (1.0 - float(tau))
        suffix = np.arange(0, int(gap), dtype=np.float64)
        weights = (suffix + 1.0) ** (-eta)
        return weights / weights.sum()

    def sample(self, n_states: int, sample_index: int | None = None) -> tuple[int, int, int, dict]:
        if n_states - 1 != self.teacher_steps:
            raise ValueError(
                f"Trajectory has {n_states - 1} teacher steps, "
                f"but sampler was configured for {self.teacher_steps}."
            )

        seen_total = int(self._seen_total)
        tau = self.tau(seen_total)
        max_gap = self.max_gap(tau)

        gap = int(np.random.randint(1, max_gap + 1))
        i_idx = int(np.random.randint(0, self.teacher_steps - gap + 1))
        j_idx = i_idx + gap
        suffix_probs = self.suffix_weights(gap, tau)
        suffix_r = int(np.random.choice(np.arange(0, gap), p=suffix_probs))
        k_idx = j_idx - suffix_r

        target_count = float(self.target_counts[gap - 1])
        seen_count = float(self._seen_counts[gap])
        self._seen_counts[gap] += 1.0
        self._seen_total = seen_total + 1

        meta = {
            "sampler_name": self.name,
            "tau": tau,
            "gap": gap,
            "max_gap": max_gap,
            "suffix_r": suffix_r,
            "target_count": target_count,
            "seen_count": seen_count,
        }
        return i_idx, k_idx, j_idx, meta


def estimate_curriculum_sampler_instances(cfg: dict) -> int:
    train_cfg = cfg.get("train", {})
    world_size = int(environ.get("WORLD_SIZE") or train_cfg.get("n_gpus", 1) or 1)
    num_workers = int(train_cfg.get("num_workers", 0) or 0)
    worker_copies = max(1, num_workers)
    return max(1, world_size) * worker_copies


def auto_local_curriculum_total_samples(cfg: dict, train_dataset_size: int) -> int:
    global_total = int(cfg["train"]["max_epoch"]) * int(train_dataset_size)
    sampler_instances = estimate_curriculum_sampler_instances(cfg)
    return max(1, int(np.ceil(float(global_total) / float(sampler_instances))))
def build_ctm_triplet_sampler(
    cfg: dict,
    split_name: str,
    train_dataset_size: int,
    fixed_triplet: tuple[int, int, int] | None = None,
):
    if fixed_triplet is not None:
        return FixedTripletSampler(fixed_triplet)

    ctm_cfg = cfg["ctm"]
    if split_name == "train":
        sampler_name = str(ctm_cfg.get("triplet_sampler", "interval_curriculum"))
    else:
        sampler_name = str(ctm_cfg.get("validation_triplet_sampler", "validation_interval"))

    if sampler_name == "interval_curriculum":
        total_samples = ctm_cfg.get("curriculum_total_samples")
        if total_samples is None:
            total_samples = auto_local_curriculum_total_samples(cfg, train_dataset_size)
        return IntervalCurriculumTripletSampler(
            teacher_steps=int(ctm_cfg["teacher_steps"]),
            total_samples=int(total_samples),
            total_epochs=int(ctm_cfg.get("curriculum_total_epochs") or cfg["train"]["max_epoch"]),
            tau_mode=str(ctm_cfg.get("curriculum_tau_mode", "epoch")),
            alpha=float(ctm_cfg.get("curriculum_alpha", 0.5)),
            delta=float(ctm_cfg.get("curriculum_delta", 0.02)),
            rho=float(ctm_cfg.get("curriculum_rho", 1.5)),
            eta0=float(ctm_cfg.get("curriculum_eta0", 2.0)),
            full_tau=float(ctm_cfg.get("curriculum_full_tau", 0.5)),
        )

    if sampler_name == "ctm_random":
        return CTMRandomTripletSampler(
            teacher_steps=int(ctm_cfg["teacher_steps"]),
            dt_max=int(ctm_cfg.get("ctm_random_dt_max") or ctm_cfg["teacher_steps"]),
            dt_strategy=str(ctm_cfg.get("ctm_random_dt_strategy", "weighted")),
            dt_weight_power=float(ctm_cfg.get("ctm_random_dt_weight_power", 1.0)),
            s_strategy=str(ctm_cfg.get("ctm_random_s_strategy", "uniform")),
        )

    if sampler_name == "rollout_anchor":
        return RolloutAnchorTripletSampler(
            eval_sample_steps=[int(step) for step in ctm_cfg.get("eval_sample_steps", [1, 2, 4, 10, 20])],
            rollout_anchor_prob=float(ctm_cfg.get("rollout_anchor_prob", 0.6)),
            teacher_dt_max=int(ctm_cfg.get("teacher_dt_max", 13)),
            teacher_dt_weight_power=float(ctm_cfg.get("teacher_dt_weight_power", 1.0)),
        )

    if sampler_name == "validation_interval":
        raw_gaps = ctm_cfg.get("validation_interval_gaps")
        gaps = [int(gap) for gap in raw_gaps] if raw_gaps else None
        return ValidationIntervalTripletSampler(
            gaps=gaps,
            tdt_mode=str(ctm_cfg.get("validation_tdt_mode", "end")),
        )

    if sampler_name in {"direct_local", "direct_mixed", "direct_on_policy"}:
        return DirectPathTripletSampler(
            stage={
                "direct_local": "local",
                "direct_mixed": "mixed",
                "direct_on_policy": "on_policy",
            }[sampler_name],
            local_gaps=[int(gap) for gap in ctm_cfg.get("local_path_gaps", [1, 3, 5])],
            deployment_probability=float(ctm_cfg.get("deployment_path_probability", 0.8)),
        )

    if sampler_name == "direct_validation":
        raw_gaps = ctm_cfg.get("validation_interval_gaps") or [1, 3, 5, 12, 13]
        return DirectPathValidationSampler([int(gap) for gap in raw_gaps])

    raise ValueError(f"Unknown CTM triplet sampler: {sampler_name}")
