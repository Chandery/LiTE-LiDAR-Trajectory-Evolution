from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from trajsculpt.data.common import limit_dataset_sequences, normalize_split_limits
from trajsculpt.data.common import DistributedEvalSampler, frame_key_from_path, make_dataloader_kwargs
from trajsculpt.data.samplers import build_ctm_triplet_sampler, rollout_state_schedule
from trajsculpt.data.geometry import geometry_sidecar_path, load_geometry_sidecar
from trajsculpt.compat import ensure_lidiff_on_path

ensure_lidiff_on_path()

from lidiff.datasets.dataloader.SemanticKITTITemporal import TemporalKITTISet
from lidiff.utils.collations import SparseSegmentCollation


def load_trajectory_manifest(output_dir: str | Path) -> dict[tuple[str, str], dict]:
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing trajectory manifest: {manifest_path}")

    records: dict[tuple[str, str], dict] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        trajectory_path = Path(record["trajectory_path"])
        if not trajectory_path.is_absolute():
            trajectory_path = output_dir / trajectory_path
        if not trajectory_path.exists():
            trajectory_path = Path(record["trajectory_path"])
        key = (str(record["sequence"]).zfill(2), str(record["frame"]))
        record["trajectory_path"] = trajectory_path
        records[key] = record

    if not records:
        raise ValueError(f"No trajectory records found in {manifest_path}")
    return records


def timestep_for_state(timesteps: np.ndarray, state_idx: int) -> int:
    if state_idx >= len(timesteps):
        return 0
    return int(timesteps[state_idx])


def validate_ctm_cache_layout(states: np.ndarray, timesteps: np.ndarray, trajectory_path) -> None:
    """Validate the cache/time contract without scanning the full point payload."""
    path = str(trajectory_path)
    if states.ndim != 3 or states.shape[-1] != 3 or states.shape[0] < 2 or states.shape[1] < 1:
        raise ValueError("Invalid CTM states shape in %s: %s" % (path, states.shape))
    if timesteps.ndim != 1 or len(timesteps) not in {states.shape[0] - 1, states.shape[0]}:
        raise ValueError(
            "CTM timesteps in %s must contain one value per state, optionally excluding the clean endpoint"
            % path
        )
    mapped = np.asarray(
        [timestep_for_state(timesteps, state_idx) for state_idx in range(states.shape[0])],
        dtype=np.int64,
    )
    if np.any(mapped < 0) or np.any(np.diff(mapped) > 0):
        raise ValueError("CTM timesteps must be monotone from noisy to clean in %s" % path)
    if int(mapped[-1]) != 0:
        raise ValueError("CTM terminal state must map to diffusion timestep 0 in %s" % path)


def sidecar_path(trajectory_path: Path, suffix: str) -> Path:
    stem = trajectory_path.stem
    if stem.endswith("_trajectory"):
        stem = stem[: -len("_trajectory")]
    return trajectory_path.with_name(f"{stem}_{suffix}.npy")


def format_sanitize_radius(radius: float) -> str:
    value = float(radius)
    if value.is_integer():
        return str(int(value))
    return f"{value:g}".replace(".", "p")


def sanitized_sidecar_suffix(base_suffix: str, radius: float) -> str:
    return f"{base_suffix}_sanitized_r{format_sanitize_radius(radius)}"


def resolve_sanitize_radius(cfg_or_radius) -> float | None:
    if cfg_or_radius is None:
        return None
    if isinstance(cfg_or_radius, dict):
        ctm_cfg = cfg_or_radius.get("ctm", cfg_or_radius)
        if ctm_cfg.get("state_sanitize_mode") != "particle_resample":
            return None
        radius = ctm_cfg.get("state_sanitize_radius")
        return float(radius) if radius is not None else None
    return float(cfg_or_radius)


def load_ctm_states_and_timesteps(
    trajectory_path: str | Path,
    use_state_mmap: bool = True,
    sanitize_radius: float | None = None,
    require_sanitized: bool = False,
):
    trajectory_path = Path(trajectory_path)
    states_suffix = sanitized_sidecar_suffix("states", sanitize_radius) if sanitize_radius is not None else "states"
    states_path = sidecar_path(trajectory_path, states_suffix)
    timesteps_path = sidecar_path(trajectory_path, "timesteps")
    if states_path.exists():
        states = np.load(states_path, mmap_mode="r" if use_state_mmap else None)
        if timesteps_path.exists():
            timesteps = np.load(timesteps_path)
        else:
            with np.load(trajectory_path) as data:
                timesteps = np.asarray(data["timesteps"], dtype=np.int64)
        validate_ctm_cache_layout(states, timesteps, trajectory_path)
        return states, timesteps
    if sanitize_radius is not None and require_sanitized:
        raise FileNotFoundError(
            f"Missing sanitized CTM states sidecar: {states_path}. "
            "Run trajsculpt prepare sanitize before training."
        )

    data = np.load(trajectory_path)
    states = np.asarray(data["states"], dtype=np.float32)
    timesteps = np.asarray(data["timesteps"], dtype=np.int64)
    validate_ctm_cache_layout(states, timesteps, trajectory_path)
    return states, timesteps


def load_ctm_final_raw(
    trajectory_path: str | Path,
    use_state_mmap: bool = True,
    sanitize_radius: float | None = None,
    require_sanitized: bool = False,
) -> np.ndarray:
    trajectory_path = Path(trajectory_path)
    final_raw_suffix = sanitized_sidecar_suffix("final_raw", sanitize_radius) if sanitize_radius is not None else "final_raw"
    final_raw_path = sidecar_path(trajectory_path, final_raw_suffix)
    if final_raw_path.exists():
        return np.asarray(np.load(final_raw_path, mmap_mode="r" if use_state_mmap else None), dtype=np.float32)
    if sanitize_radius is not None and require_sanitized:
        raise FileNotFoundError(
            f"Missing sanitized CTM final_raw sidecar: {final_raw_path}. "
            "Run trajsculpt prepare sanitize before training."
        )
    with np.load(trajectory_path) as data:
        return np.asarray(data["final_raw"], dtype=np.float32)


def load_teacher_condition(trajectory_path: str | Path) -> np.ndarray:
    with np.load(trajectory_path) as data:
        if "condition" not in data:
            raise ValueError("LiDPM trajectory is missing its condition cloud: %s" % trajectory_path)
        condition = np.asarray(data["condition"], dtype=np.float32)
    if condition.ndim != 2 or condition.shape[1] != 3 or condition.shape[0] < 1:
        raise ValueError("Invalid teacher condition shape in %s: %s" % (trajectory_path, condition.shape))
    if not np.isfinite(condition).all():
        raise ValueError("Teacher condition contains non-finite points: %s" % trajectory_path)
    return condition


def base_cache_path(base_cache_dir: str | Path, sequence: str, frame: str) -> Path:
    return Path(base_cache_dir) / f"seq_{str(sequence).zfill(2)}" / f"{frame}_base.npz"


def load_base_cache(cache_path: str | Path, filename: str):
    with np.load(cache_path) as data:
        return [
            torch.from_numpy(np.asarray(data["pcd_full"], dtype=np.float32)),
            torch.from_numpy(np.asarray(data["mean"], dtype=np.float32)),
            torch.from_numpy(np.asarray(data["std"], dtype=np.float32)),
            torch.from_numpy(np.asarray(data["pcd_part"], dtype=np.float32)),
            filename,
        ]


class CTMTrajectoryDataset(Dataset):
    def __init__(
        self,
        base_dataset: TemporalKITTISet,
        trajectory_records: dict[tuple[str, str], dict],
        triplet_sampler,
        log_nn_timing: bool,
        use_state_mmap: bool,
        base_cache_dir: str | None,
        geometry_sidecar_dir: str | None,
        geometry_sidecar_required: bool,
        repeat_first_frame: bool,
        sanitize_radius: float | None,
        require_sanitized: bool,
        repeat_count: int | None = None,
        rollout_steps: int = 4,
        teacher_name: str = "lidiff",
    ):
        self.base_dataset = base_dataset
        self.trajectory_records = trajectory_records
        self.triplet_sampler = triplet_sampler
        self.log_nn_timing = bool(log_nn_timing)
        self.use_state_mmap = bool(use_state_mmap)
        self.base_cache_dir = base_cache_dir
        self.geometry_sidecar_dir = geometry_sidecar_dir
        self.geometry_sidecar_required = bool(geometry_sidecar_required)
        self.repeat_first_frame = bool(repeat_first_frame)
        self.sanitize_radius = sanitize_radius
        self.require_sanitized = bool(require_sanitized)
        self.repeat_count = repeat_count
        self.rollout_steps = int(rollout_steps)
        self.teacher_name = str(teacher_name)
        self._epoch = mp.Value("i", 0)
        self.indices: list[int] = []

        for idx, filename in enumerate(self.base_dataset.points_datapath):
            if frame_key_from_path(filename) in self.trajectory_records:
                self.indices.append(idx)

        if not self.indices:
            raise ValueError("No base dataset frames match the trajectory manifest.")
        if self.repeat_first_frame:
            repeat_count = int(self.repeat_count or len(self.indices))
            self.indices = [self.indices[0] for _ in range(max(1, repeat_count))]

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch: int) -> None:
        epoch = max(0, int(epoch))
        with self._epoch.get_lock():
            self._epoch.value = epoch
        if hasattr(self.triplet_sampler, "set_epoch"):
            self.triplet_sampler.set_epoch(epoch)

    def current_epoch(self) -> int:
        with self._epoch.get_lock():
            return int(self._epoch.value)

    def sample_triplet(self, n_states: int) -> tuple[int, int, int]:
        if hasattr(self.triplet_sampler, "set_epoch"):
            self.triplet_sampler.set_epoch(self.current_epoch())
        t_idx, tdt_idx, s_idx, _ = self.triplet_sampler.sample(n_states)
        return t_idx, tdt_idx, s_idx

    def __getitem__(self, index: int):
        if hasattr(self.triplet_sampler, "set_epoch"):
            self.triplet_sampler.set_epoch(self.current_epoch())
        base_index = self.indices[index]
        filename = self.base_dataset.points_datapath[base_index]
        key = frame_key_from_path(filename)
        cache_path = None
        if self.base_cache_dir:
            cache_path = base_cache_path(self.base_cache_dir, key[0], key[1])
        if cache_path is not None and cache_path.exists():
            item = load_base_cache(cache_path, filename)
        else:
            item = self.base_dataset[base_index]
        record = self.trajectory_records[key]
        if self.teacher_name == "lidpm":
            item[3] = torch.from_numpy(load_teacher_condition(record["trajectory_path"]))
        states, timesteps = load_ctm_states_and_timesteps(
            record["trajectory_path"],
            self.use_state_mmap,
            sanitize_radius=self.sanitize_radius,
            require_sanitized=self.require_sanitized,
        )

        t_idx, tdt_idx, s_idx, sampler_meta = self.triplet_sampler.sample(states.shape[0], sample_index=index)
        if not 0 <= t_idx <= tdt_idx <= s_idx < states.shape[0]:
            raise ValueError(
                "CTM cache triplets must follow noisy-to-clean state order, got %d -> %d -> %d in %s"
                % (t_idx, tdt_idx, s_idx, record["trajectory_path"])
            )

        x_t = np.asarray(states[t_idx], dtype=np.float32)
        x_tdt = np.asarray(states[tdt_idx], dtype=np.float32)
        x_s = np.asarray(states[s_idx], dtype=np.float32)
        if self.log_nn_timing:
            print(
                "CTM triplet: "
                f"frame={key[0]}/{key[1]} "
                f"states={t_idx}->{tdt_idx}->{s_idx}",
                flush=True,
            )

        t_timestep = timestep_for_state(timesteps, t_idx)
        tdt_timestep = timestep_for_state(timesteps, tdt_idx)
        s_timestep = timestep_for_state(timesteps, s_idx)
        if not t_timestep >= tdt_timestep >= s_timestep:
            raise ValueError("CTM triplet diffusion times are not monotone in %s" % record["trajectory_path"])

        rollout_indices = rollout_state_schedule(states.shape[0] - 1, self.rollout_steps)
        rollout_timesteps = np.asarray(
            [timestep_for_state(timesteps, state_idx) for state_idx in rollout_indices],
            dtype=np.int64,
        )
        rollout_teacher_states = np.stack(
            [np.asarray(states[state_idx], dtype=np.float32) for state_idx in rollout_indices],
            axis=0,
        )
        geometry = None
        if self.geometry_sidecar_dir:
            geometry_path = geometry_sidecar_path(self.geometry_sidecar_dir, key[0], key[1])
            if geometry_path.exists():
                geometry = load_geometry_sidecar(geometry_path, source_points=item[0])
            elif self.geometry_sidecar_required:
                raise FileNotFoundError(
                    "Missing required geometry sidecar: %s. Run trajsculpt prepare geometry-sidecars."
                    % geometry_path
                )
        micro_teacher_states = np.stack(
            [np.asarray(states[state_idx], dtype=np.float32) for state_idx in range(t_idx, s_idx + 1)],
            axis=0,
        )
        state_timesteps = np.asarray(
            [timestep_for_state(timesteps, state_idx) for state_idx in range(states.shape[0])],
            dtype=np.int64,
        )
        return [
            *item,
            torch.from_numpy(x_t),
            torch.from_numpy(x_tdt),
            torch.from_numpy(x_s),
            t_timestep,
            tdt_timestep,
            s_timestep,
            int(t_idx),
            int(tdt_idx),
            int(s_idx),
            str(record["trajectory_path"]),
            sampler_meta,
            torch.from_numpy(np.asarray(states[0], dtype=np.float32)),
            torch.from_numpy(rollout_timesteps),
            torch.from_numpy(rollout_teacher_states),
            geometry,
            torch.from_numpy(micro_teacher_states),
            torch.from_numpy(state_timesteps),
        ]


class CTMTrajectoryCollation:
    def __init__(self):
        self.base_collate = SparseSegmentCollation()

    def __call__(self, data):
        batch = self.base_collate([item[:5] for item in data])
        batch["x_t"] = torch.stack([item[5].float() for item in data])
        batch["x_tdt"] = torch.stack([item[6].float() for item in data])
        batch["x_s_teacher"] = torch.stack([item[7].float() for item in data])
        batch["t_index"] = torch.tensor([item[8] for item in data], dtype=torch.long)
        batch["tdt_index"] = torch.tensor([item[9] for item in data], dtype=torch.long)
        batch["s_index"] = torch.tensor([item[10] for item in data], dtype=torch.long)
        batch["state_t_idx"] = torch.tensor([item[11] for item in data], dtype=torch.long)
        batch["state_tdt_idx"] = torch.tensor([item[12] for item in data], dtype=torch.long)
        batch["state_s_idx"] = torch.tensor([item[13] for item in data], dtype=torch.long)
        batch["trajectory_path"] = tuple(item[14] for item in data)
        metas = [item[15] for item in data]
        batch["sampler_name"] = tuple(meta["sampler_name"] for meta in metas)
        batch["curriculum_tau"] = torch.tensor([meta["tau"] for meta in metas], dtype=torch.float32)
        batch["curriculum_gap"] = torch.tensor([meta["gap"] for meta in metas], dtype=torch.float32)
        batch["curriculum_max_gap"] = torch.tensor([meta["max_gap"] for meta in metas], dtype=torch.float32)
        batch["curriculum_suffix_r"] = torch.tensor([meta["suffix_r"] for meta in metas], dtype=torch.float32)
        batch["curriculum_target_count"] = torch.tensor([meta["target_count"] for meta in metas], dtype=torch.float32)
        batch["curriculum_seen_count"] = torch.tensor([meta["seen_count"] for meta in metas], dtype=torch.float32)
        batch["rollout_start"] = torch.stack([item[16].float() for item in data])
        batch["rollout_timesteps"] = torch.stack([item[17].long() for item in data])
        batch["rollout_teacher_states"] = torch.stack([item[18].float() for item in data])
        geometries = [item[19] for item in data]
        if all(geometry is not None for geometry in geometries):
            batch["geometry"] = {
                key: torch.stack([geometry[key] for geometry in geometries])
                for key in geometries[0]
            }
        elif any(geometry is not None for geometry in geometries):
            raise ValueError("A batch cannot mix present and missing geometry sidecars")
        else:
            batch["geometry"] = None
        micro_lengths = torch.tensor([item[20].shape[0] - 1 for item in data], dtype=torch.long)
        maximum = int(micro_lengths.max().item()) + 1
        batch_size = len(data)
        point_count = int(data[0][20].shape[1])
        micro_states = torch.zeros((batch_size, maximum, point_count, 3), dtype=torch.float32)
        micro_mask = torch.zeros((batch_size, maximum), dtype=torch.bool)
        for index, item in enumerate(data):
            length = int(item[20].shape[0])
            micro_states[index, :length] = item[20].float()
            micro_mask[index, :length] = True
        batch["micro_teacher_states"] = micro_states
        batch["micro_state_mask"] = micro_mask
        batch["micro_lengths"] = micro_lengths
        batch["trajectory_state_timesteps"] = torch.stack([item[21].long() for item in data])
        return batch


class CTMTrajectoryDataModule(LightningDataModule):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.trajectory_records = self.filter_trajectory_records(
            load_trajectory_manifest(cfg["ctm"]["teacher_trajectory_dir"])
        )
        expected_teacher = str(cfg["ctm"].get("teacher_name", "lidiff"))
        observed_teachers = {str(record.get("teacher_name", "lidiff")) for record in self.trajectory_records.values()}
        if observed_teachers != {expected_teacher}:
            raise ValueError(
                "Trajectory teacher mismatch: config=%s manifest=%s"
                % (expected_teacher, sorted(observed_teachers))
            )
        self.split_sample_limits = normalize_split_limits(cfg["data"].get("split_sample_limits"))
        self.train_dataset_instance: CTMTrajectoryDataset | None = None

    def filter_trajectory_records(self, records: dict[tuple[str, str], dict]) -> dict[tuple[str, str], dict]:
        quality_path = self.cfg["ctm"].get("trajectory_quality_path")
        max_state_abs = self.cfg["ctm"].get("max_state_abs")
        if not quality_path:
            return records

        quality_file = Path(quality_path)
        if not quality_file.is_file():
            raise FileNotFoundError(f"Missing CTM trajectory quality report: {quality_file}")
        quality = json.loads(quality_file.read_text(encoding="utf-8"))
        is_sanitize_report = quality.get("sanitize_mode") == "particle_resample"
        if not is_sanitize_report and max_state_abs is None:
            raise ValueError("ctm.max_state_abs is required for raw CTM trajectory quality reports.")
        by_key = {
            (str(item["sequence"]).zfill(2), str(item["frame"])): item
            for item in quality.get("records", [])
        }
        threshold = float(max_state_abs) if max_state_abs is not None else None
        filtered = {}
        dropped = 0
        for key, record in records.items():
            item = by_key.get(key)
            if item is None:
                dropped += 1
                continue
            if is_sanitize_report:
                keep = bool(item.get("valid", False))
            else:
                keep = bool(item.get("finite", False)) and float(item.get("max_abs", float("inf"))) <= float(threshold)
            if keep:
                filtered[key] = record
            else:
                dropped += 1
        if not filtered:
            raise ValueError(f"All CTM trajectory records were filtered by {quality_file}")
        print(
            "CTM trajectory quality filter: "
            f"kept={len(filtered)} dropped={dropped} "
            f"report={quality_file} "
            f"max_state_abs={threshold if threshold is not None else '<none>'}",
            flush=True,
        )
        return filtered

    def make_dataset(self, seqs, split, split_name: str):
        base_dataset = TemporalKITTISet(
            data_dir=self.cfg["data"]["data_dir"],
            seqs=seqs,
            split=split,
            resolution=self.cfg["data"]["resolution"],
            num_points=self.cfg["data"]["num_points"],
            max_range=self.cfg["data"]["max_range"],
            dataset_norm=self.cfg["data"]["dataset_norm"],
            std_axis_norm=self.cfg["data"]["std_axis_norm"],
        )
        base_dataset = limit_dataset_sequences(base_dataset, self.split_sample_limits.get(split_name))
        fixed_triplet = None
        requested_sampler = (
            self.cfg["ctm"].get("triplet_sampler")
            if split_name == "train"
            else self.cfg["ctm"].get("validation_triplet_sampler")
        )
        if requested_sampler == "fixed":
            validation_t_idx = self.cfg["ctm"].get("validation_t_idx")
            validation_tdt_idx = self.cfg["ctm"].get("validation_tdt_idx")
            validation_s_idx = self.cfg["ctm"].get("validation_s_idx")
            if validation_t_idx is not None and validation_s_idx is not None:
                validation_tdt_idx = int(validation_tdt_idx) if validation_tdt_idx is not None else int(validation_t_idx) + 1
                fixed_triplet = (int(validation_t_idx), validation_tdt_idx, int(validation_s_idx))

        triplet_sampler = build_ctm_triplet_sampler(
            self.cfg,
            split_name=split_name,
            train_dataset_size=len(base_dataset),
            fixed_triplet=fixed_triplet,
        )

        dataset = CTMTrajectoryDataset(
            base_dataset=base_dataset,
            trajectory_records=self.trajectory_records,
            triplet_sampler=triplet_sampler,
            log_nn_timing=self.cfg["ctm"].get("log_nn_timing", False),
            use_state_mmap=self.cfg["ctm"].get("use_state_mmap", True),
            base_cache_dir=self.cfg["ctm"].get("base_cache_dir"),
            geometry_sidecar_dir=self.cfg["ctm"].get("geometry_sidecar_dir"),
            geometry_sidecar_required=bool(self.cfg["ctm"].get("geometry_sidecar_required", False)),
            repeat_first_frame=bool(split_name != "train" and self.cfg["ctm"].get("validation_repeat_first_frame", False)),
            sanitize_radius=resolve_sanitize_radius(self.cfg),
            require_sanitized=bool(self.cfg["ctm"].get("state_sanitize_required", False)),
            repeat_count=int(self.cfg["ctm"].get("validation_repeat_count") or self.cfg["ctm"].get("teacher_steps", 50)),
            rollout_steps=int(self.cfg["ctm"].get("sample_steps", 4)),
            teacher_name=self.cfg["ctm"].get("teacher_name", "lidiff"),
        )
        if split_name == "train":
            self.train_dataset_instance = dataset
        return dataset

    def set_epoch(self, epoch: int) -> None:
        if self.train_dataset_instance is not None:
            self.train_dataset_instance.set_epoch(epoch)

    def train_dataloader(self):
        dataset = self.make_dataset(self.cfg["data"]["train"], self.cfg["data"]["split"], "train")
        return DataLoader(
            dataset,
            batch_size=self.cfg["train"]["batch_size"],
            collate_fn=CTMTrajectoryCollation(),
            **make_dataloader_kwargs(self.cfg, is_train=True),
        )

    def val_dataloader(self):
        dataset = self.make_dataset(self.cfg["data"]["validation"], "validation", "validation")
        sampler = DistributedEvalSampler(dataset)
        return DataLoader(
            dataset,
            batch_size=int(self.cfg["train"].get("validation_batch_size", 1)),
            sampler=sampler,
            collate_fn=CTMTrajectoryCollation(),
            **make_dataloader_kwargs(self.cfg, is_train=False),
        )

    def standalone_eval_dataloader(self, split: str):
        """Build an ordered single-frame loader for independent checkpoint evaluation."""
        if split == "validation":
            sequences = self.cfg["data"]["validation"]
            dataset_split = "validation"
            split_name = "validation"
        elif split == "train":
            sequences = self.cfg["data"]["train"]
            dataset_split = self.cfg["data"]["split"]
            split_name = "train"
        else:
            raise ValueError("Standalone evaluation split must be train or validation")

        dataset = self.make_dataset(sequences, dataset_split, split_name)
        sampler = DistributedEvalSampler(dataset)
        return DataLoader(
            dataset,
            batch_size=1,
            sampler=sampler,
            collate_fn=CTMTrajectoryCollation(),
            **make_dataloader_kwargs(self.cfg, is_train=False),
        )
