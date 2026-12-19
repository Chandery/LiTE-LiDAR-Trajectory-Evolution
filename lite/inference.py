"""Teacher-free LiTE inference: a single LiDAR scan in, a completed scene out.

Nothing here reads teacher trajectories or other training artifacts. The
start state is built from the scan, the transition schedule comes from the
DDIM timestep grid of the distilled LiDiff teacher, and the network runs with
the EMA (target) weights, exactly as in the paper benchmark.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from lite.compat import ensure_lidiff_on_path
from lite.config import ProjectConfig
from lite.runtime.rollout import rollout, trajectory_schedule

INFERENCE_FORMAT = "lite-inference-v1"
INFERENCE_PREFIXES = ("target_partial_encoder.", "target_student.")
MIN_RANGE = 3.5
MIN_HEIGHT = -4.0


def file_md5(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def export_inference_checkpoint(source: str, destination: str) -> Dict[str, object]:
    """Keep only the EMA weights used at inference; drop optimizer and run metadata."""
    payload = torch.load(source, map_location="cpu", weights_only=False)
    state_dict = payload.get("state_dict", payload)
    weights = {
        name: value.detach().clone().contiguous()
        for name, value in state_dict.items()
        if name.startswith(INFERENCE_PREFIXES)
    }
    if not weights:
        raise ValueError("%s has no target_* (EMA) weights" % source)
    result = {"format": INFERENCE_FORMAT, "state_dict": weights}
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, destination)
    return {
        "tensors": len(weights),
        "parameters": int(sum(value.numel() for value in weights.values())),
        "md5": file_md5(destination),
    }


def load_inference_model(config: ProjectConfig, checkpoint: str, device: torch.device):
    """Load either an exported inference checkpoint or a full Lightning checkpoint."""
    from lite.training.module import CTMDistillationModule

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") == INFERENCE_FORMAT:
        model = CTMDistillationModule(config)
        if model.target_student is None or model.target_partial_encoder is None:
            raise RuntimeError("the configuration does not build EMA target networks")
        result = model.load_state_dict(payload["state_dict"], strict=False)
        unexpected = list(result.unexpected_keys)
        missing_target = [name for name in result.missing_keys if name.startswith(INFERENCE_PREFIXES)]
        if unexpected or missing_target:
            raise RuntimeError(
                "checkpoint does not match the configuration: unexpected=%s missing=%s"
                % (unexpected[:5], missing_target[:5])
            )
    else:
        model = CTMDistillationModule.load_from_checkpoint(checkpoint, config=config, map_location="cpu")
    return model.to(device).eval()


def sampling_tables(config: ProjectConfig) -> Tuple[np.ndarray, np.ndarray]:
    """DDIM timestep grid of the distilled teacher and the matching state table."""
    from lite.tools.precompute_trajectory import build_teacher_scheduler

    scheduler = build_teacher_scheduler(
        {
            "t_steps": config.sampler.diffusion_timesteps,
            "beta_start": config.sampler.beta_start,
            "beta_end": config.sampler.beta_end,
        },
        "ddim_eta0",
        config.sampler.teacher_steps,
    )
    scheduler_timesteps = np.asarray(scheduler.timesteps.cpu(), dtype=np.int64)
    state_timesteps = np.concatenate((scheduler_timesteps, np.asarray([0], dtype=np.int64)))
    return scheduler_timesteps, state_timesteps


def load_scan(path: str) -> np.ndarray:
    """Read a KITTI ``.bin`` (x, y, z, intensity), ``.npy`` or ``.ply`` scan as (N, 3)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".bin":
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]
    if suffix == ".npy":
        return np.load(path)[:, :3].astype(np.float32)
    if suffix in (".ply", ".pcd"):
        import open3d as o3d

        return np.asarray(o3d.io.read_point_cloud(path).points, dtype=np.float32)
    raise ValueError("unsupported scan format: %s" % path)


def filter_scan(points: np.ndarray, max_range: float, labels: Optional[np.ndarray] = None) -> np.ndarray:
    """LiDiff input filtering: optional static-class mask, 3.5 m < range < max_range, z > -4 m."""
    points = np.asarray(points, dtype=np.float32)[:, :3]
    if labels is not None:
        semantic = np.asarray(labels, dtype=np.uint32).reshape(-1) & 0xFFFF
        points = points[(semantic < 252) & (semantic > 1)]
    distance = np.linalg.norm(points, axis=1)
    points = points[(distance < max_range) & (distance > MIN_RANGE)]
    return points[points[:, 2] > MIN_HEIGHT]


def prepare_batch(
    scan: np.ndarray,
    config: ProjectConfig,
    device: torch.device,
    reference: Optional[np.ndarray] = None,
) -> dict:
    """Subsample the scan with LiDiff's farthest-point sampling.

    The VCLT matcher maps voxel coordinates back to metric space with the
    per-frame ``mean``/``std``. LiDiff computes these from ``reference`` (its
    full-map ground truth during evaluation). Without a reference they are
    computed from the scan itself, which is the only option for new data.
    """
    ensure_lidiff_on_path()
    from lidiff.utils.collations import point_set_to_sparse

    num_points = int(config.data.num_points)
    full = scan if reference is None else np.asarray(reference, dtype=np.float32)
    p_full, mean, std, p_part, _ = point_set_to_sparse(
        full,
        scan,
        num_points,
        int(num_points / 10.0),
        float(config.data.resolution),
        "scan",
    )
    return {
        "pcd_part": p_part[None].float().to(device),
        "mean": torch.as_tensor(mean)[None].float().to(device),
        "std": torch.as_tensor(std)[None].float().to(device),
    }


def postprocess(prediction: np.ndarray, scan: np.ndarray, max_range: float) -> np.ndarray:
    """LiDiff post-processing: crop to the range and to the scan's height band."""
    prediction = np.asarray(prediction, dtype=np.float32)
    scan = np.asarray(scan, dtype=np.float32)
    result = prediction[np.linalg.norm(prediction, axis=1) < float(max_range)]
    maximum = float(scan[:, 2].max())
    minimum = float(scan[:, 2].mean() - 2.0 * scan[:, 2].std())
    return result[(result[:, 2] < maximum) & (result[:, 2] > minimum)]


class LiDiffRefiner:
    """The fixed LiDiff refinement network (``refine_net.ckpt``), used for † results."""

    def __init__(self, checkpoint: str, resolution: float, device: torch.device):
        ensure_lidiff_on_path()
        import lidiff.models.minkunet as minknet

        self.device = device
        self.resolution = float(resolution)
        self.network = minknet.MinkUNet(in_channels=3, out_channels=18).to(device).eval()
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = {
            name[len("model_refine."):]: value
            for name, value in payload["state_dict"].items()
            if name.startswith("model_refine.")
        }
        self.network.load_state_dict(state, strict=True)

    @torch.no_grad()
    def __call__(self, points: np.ndarray) -> np.ndarray:
        import MinkowskiEngine as ME

        if len(points) == 0:
            return np.empty((0, 3), dtype=np.float32)
        value = torch.as_tensor(points, dtype=torch.float32, device=self.device)[None]
        feats = ME.utils.batched_coordinates(list(value), dtype=torch.float32, device=self.device)
        field = ME.TensorField(
            features=feats[:, 1:],
            coordinates=torch.round(feats / self.resolution),
            quantization_mode=ME.SparseTensorQuantizationMode.UNWEIGHTED_AVERAGE,
            minkowski_algorithm=ME.MinkowskiAlgorithm.SPEED_OPTIMIZED,
            device=self.device,
        )
        offsets = self.network(field).reshape(-1, 6, 3)
        return (field.F[:, None, :] + offsets).reshape(-1, 3).cpu().numpy().astype(np.float32)


class LiTECompleter:
    """Run S LiTE transitions on prepared batches."""

    def __init__(self, config: ProjectConfig, checkpoint: str, device: torch.device):
        self.config = config
        self.device = device
        self.model = load_inference_model(config, checkpoint, device)
        self.scheduler_timesteps, self.state_timesteps = sampling_tables(config)

    @torch.no_grad()
    def complete(self, batch: dict, steps: int, seed: Optional[int] = None) -> np.ndarray:
        table = torch.as_tensor(self.state_timesteps, device=self.device)[None]
        runtime_batch = dict(batch, trajectory_state_timesteps=table)
        if seed is not None:
            torch.manual_seed(int(seed))
        start = self.model.build_initial_state(batch["pcd_part"])
        _, schedule = trajectory_schedule(self.scheduler_timesteps, table.shape[1], int(steps))
        predict: Callable = lambda x, t, s: self.model.target_forward(x, t, s, runtime_batch)
        return rollout(start, schedule, predict)[0].cpu().numpy().astype(np.float32)


def seed_everything(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def complete_scan(
    completer: LiTECompleter,
    raw_points: np.ndarray,
    steps: List[int],
    labels: Optional[np.ndarray] = None,
    refiner: Optional[LiDiffRefiner] = None,
    seed: int = 842,
    reference: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    config = completer.config
    seed_everything(seed)
    scan = filter_scan(raw_points, float(config.data.max_range), labels)
    batch = prepare_batch(scan, config, completer.device, reference)
    conditioning = batch["pcd_part"][0].cpu().numpy()
    outputs = {"input": conditioning}
    for value in steps:
        raw = completer.complete(batch, value, seed)
        post = postprocess(raw, conditioning, float(config.data.max_range))
        outputs["step_%d" % value] = post
        if refiner is not None:
            outputs["step_%d_refined" % value] = refiner(post)
    return outputs
