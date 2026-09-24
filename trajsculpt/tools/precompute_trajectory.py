from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import click
import numpy as np
import torch
import yaml
from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    DPMSolverSinglestepScheduler,
    HeunDiscreteScheduler,
)

from trajsculpt.config import load_config
from trajsculpt.runtime.gpu import configure_visible_gpus
from trajsculpt.compat import ensure_lidiff_on_path, ensure_lidpm_on_path
ensure_lidiff_on_path()


TEACHER_SOLVERS = (
    "sde_dpmpp_multistep_order2",
    "dpmpp_multistep_order1",
    "dpmpp_singlestep_order2",
    "ddim_eta0",
    "heun_probability_flow",
)


def build_teacher_scheduler(diff_hparams: dict, solver: str, denoising_steps: int):
    """Build an explicit teacher scheduler without changing LiDiff checkpoints."""
    common = {
        "num_train_timesteps": int(diff_hparams["t_steps"]),
        "beta_start": float(diff_hparams["beta_start"]),
        "beta_end": float(diff_hparams["beta_end"]),
        "beta_schedule": "linear",
    }
    if solver == "sde_dpmpp_multistep_order2":
        scheduler = DPMSolverMultistepScheduler(
            **common, algorithm_type="sde-dpmsolver++", solver_order=2
        )
        inference_steps = int(denoising_steps)
    elif solver == "dpmpp_multistep_order1":
        scheduler = DPMSolverMultistepScheduler(
            **common, algorithm_type="dpmsolver++", solver_order=1
        )
        inference_steps = int(denoising_steps)
    elif solver == "dpmpp_singlestep_order2":
        scheduler = DPMSolverSinglestepScheduler(
            **common, algorithm_type="dpmsolver++", solver_order=2
        )
        inference_steps = int(denoising_steps)
    elif solver == "ddim_eta0":
        scheduler = DDIMScheduler(
            **common,
            prediction_type="epsilon",
            clip_sample=False,
            timestep_spacing="linspace",
        )
        inference_steps = int(denoising_steps)
    elif solver == "heun_probability_flow":
        scheduler = HeunDiscreteScheduler(
            **common,
            prediction_type="epsilon",
            clip_sample=False,
            timestep_spacing="linspace",
        )
        # Diffusers Heun performs 2*N-1 model evaluations. Choose the largest
        # schedule that stays within the requested NFE budget.
        inference_steps = max(2, (int(denoising_steps) + 1) // 2)
    else:
        raise ValueError("Unknown teacher solver: %s" % solver)
    scheduler.set_timesteps(inference_steps)
    return scheduler


def scheduler_to_device(scheduler, device: torch.device) -> None:
    """Move tensor-valued scheduler state used by diffusers 0.18 to one device."""
    for name, value in vars(scheduler).items():
        if torch.is_tensor(value):
            setattr(scheduler, name, value.to(device))


def build_lidpm_scheduler(diff_hparams: dict, starting_point: int, denoising_steps: int):
    full_betas = torch.linspace(
        float(diff_hparams["beta_start"]),
        float(diff_hparams["beta_end"]),
        int(diff_hparams["t_steps"]),
    )
    beta_end = float(full_betas[int(starting_point)].item())
    scheduler = DPMSolverMultistepScheduler(
        num_train_timesteps=int(starting_point),
        beta_start=float(diff_hparams["beta_start"]),
        beta_end=beta_end,
        beta_schedule="linear",
        algorithm_type="sde-dpmsolver++",
        solver_order=2,
    )
    scheduler.set_timesteps(int(denoising_steps))
    return scheduler


def load_scan(scan_path: Path) -> np.ndarray:
    return np.fromfile(scan_path, dtype=np.float32).reshape((-1, 4))[:, :3]


def parse_sequences(sequences: str) -> list[str]:
    parsed = []
    for chunk in sequences.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_text, end_text = chunk.split("-", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise ValueError("Invalid sequence range: %s" % chunk)
            parsed.extend("%02d" % sequence for sequence in range(start, end + 1))
        else:
            parsed.append(chunk.zfill(2))
    return parsed


def select_scan_paths(
    sequence_root: Path,
    sequences: list[str],
    start_frame: int,
    max_frames: int | None,
    stride: int,
):
    selected = []
    global_index = 0
    for sequence in sequences:
        velodyne = sequence_root / sequence / "velodyne"
        if not velodyne.is_dir():
            raise FileNotFoundError("Missing velodyne directory: %s" % velodyne)
        scans = sorted(velodyne.glob("*.bin"))[start_frame::stride]
        if max_frames is not None:
            scans = scans[:max_frames]
        for scan in scans:
            selected.append((global_index, sequence, scan))
            global_index += 1
    return selected


def shard_selected(selected, shard_count: int):
    if shard_count <= 1:
        return [selected]
    shards = [[] for _ in range(shard_count)]
    for index, item in enumerate(selected):
        shards[index % shard_count].append(item)
    return [shard for shard in shards if shard]


class LiDiffTrajectoryTeacher:
    def __init__(
        self,
        diff_ckpt: Path,
        refine_ckpt: Path,
        denoising_steps: int,
        cond_weight: float,
        num_points: int | None,
        max_range: float,
        solver: str = "sde_dpmpp_multistep_order2",
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("LiDiff trajectory precomputation requires CUDA.")

        from lidiff.tools.diff_completion_pipeline import DiffCompletion

        self.teacher = DiffCompletion(str(diff_ckpt), str(refine_ckpt), denoising_steps, cond_weight)
        if num_points is not None:
            self.teacher.hparams["data"]["num_points"] = int(num_points)
        self.teacher.hparams["data"]["max_range"] = float(max_range)
        self.solver = str(solver)
        self.denoising_steps = int(denoising_steps)
        self.diff_hparams = dict(self.teacher.hparams["diff"])
        self.hparams = self.teacher.hparams

    def reset_scheduler(self) -> None:
        # Diffusers schedulers retain multistep model history and step indices.
        # A trajectory is an independent solve, so no state may cross frames.
        self.teacher.dpm_scheduler = build_teacher_scheduler(
            self.diff_hparams, self.solver, self.denoising_steps
        )
        scheduler_to_device(self.teacher.dpm_scheduler, self.teacher.device)

    @torch.no_grad()
    def complete_scan_with_trajectory(self, scan: np.ndarray):
        self.reset_scheduler()
        scan = self.teacher.preprocess_scan(scan)
        x_feats = scan + torch.randn(scan.shape, device=self.teacher.device)
        x_t = self.teacher.points_to_tensor(x_feats)
        x_init = scan
        x_cond = self.teacher.points_to_tensor(scan)
        x_uncond = self.teacher.points_to_tensor(torch.zeros_like(scan))
        scheduler_to_device(self.teacher.dpm_scheduler, self.teacher.device)

        states = [x_t.F.reshape(1, -1, 3).detach().cpu().numpy()[0].astype(np.float32)]
        timesteps = []
        for step_t in self.teacher.dpm_scheduler.timesteps:
            step_t = step_t.to(self.teacher.device)
            model_t = torch.round(step_t).long()[None]
            timesteps.append(int(model_t.item()))
            input_noise = x_t.F.reshape(model_t.shape[0], -1, 3) - x_init
            model_input = self.teacher.dpm_scheduler.scale_model_input(input_noise, step_t)
            model_points = x_init + model_input
            model_field = self.teacher.points_to_tensor(model_points)
            noise_t = self.teacher.classfree_forward(model_field, x_cond, x_uncond, model_t)
            step_kwargs = {"eta": 0.0} if self.solver == "ddim_eta0" else {}
            previous = self.teacher.dpm_scheduler.step(
                noise_t, step_t, input_noise, **step_kwargs
            )["prev_sample"]
            x_t = x_init + previous
            x_t = self.teacher.points_to_tensor(x_t)
            states.append(x_t.F.reshape(1, -1, 3).detach().cpu().numpy()[0].astype(np.float32))
            x_cond, x_uncond = self.teacher.reset_partial_pcd(x_cond, x_uncond)
            torch.cuda.empty_cache()

        final_raw = states[-1]
        final_post = self.teacher.postprocess_scan(final_raw, scan)
        return {
            "x_init": states[0],
            "states": np.stack(states, axis=0),
            "timesteps": np.asarray(timesteps, dtype=np.int64),
            "condition": scan.reshape(-1, 3)[: scan.shape[1] // 10].detach().cpu().numpy().astype(np.float32),
            "final_raw": final_raw.astype(np.float32),
            "final_post": final_post.astype(np.float32),
        }


class LiDPMTrajectoryTeacher:
    def __init__(
        self,
        checkpoint: Path,
        denoising_steps: int,
        starting_point: int,
        cond_weight: float,
        num_points: int,
        duplication_factor: int,
        max_range: float,
        runtime_dir: Path,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("LiDPM trajectory precomputation requires CUDA.")
        ensure_lidpm_on_path()
        from lidpm.scripts.inference_dpmSolver import DiffCompletion

        if int(denoising_steps) != 20 or int(starting_point) != 300:
            raise ValueError("LiDPM requires denoising_steps=20 and starting_point=300")
        if float(max_range) != 50.0:
            raise ValueError("The official LiDPM radius protocol requires max_range=50")
        runtime_dir.mkdir(parents=True, exist_ok=True)
        teacher_config = {
            "diff": str(checkpoint),
            "denoising_steps": int(denoising_steps),
            "starting_point": int(starting_point),
            "cond_weight": float(cond_weight),
            "range": "radius",
            "num_points": int(num_points),
            "duplication_factor": int(duplication_factor),
        }
        self.teacher = DiffCompletion(teacher_config, str(runtime_dir))
        self.denoising_steps = int(denoising_steps)
        self.starting_point = int(starting_point)
        self.diff_hparams = dict(self.teacher.hparams["diff"])

    def reset_scheduler(self) -> None:
        self.teacher.dpm_scheduler = build_lidpm_scheduler(
            self.diff_hparams,
            self.starting_point,
            self.denoising_steps,
        )
        scheduler_to_device(self.teacher.dpm_scheduler, self.teacher.device)

    @torch.no_grad()
    def complete_scan_with_trajectory(self, scan: np.ndarray):
        self.reset_scheduler()
        input_pcd, condition = self.teacher.preprocess_scan(scan)
        noise = torch.randn(input_pcd.shape, device=self.teacher.device)
        initial_timestep = torch.full(
            (1,), self.starting_point - 1, dtype=torch.long, device=self.teacher.device
        )
        noised = self.teacher.q_sample(input_pcd, initial_timestep, noise)
        x_full = self.teacher.points_to_tensor(noised)
        x_cond = self.teacher.points_to_tensor(condition)
        x_uncond = self.teacher.points_to_tensor(torch.zeros_like(condition))
        states = [x_full.F.reshape(1, -1, 3)[0].detach().cpu().numpy().astype(np.float32)]
        timesteps = []
        for step_t in self.teacher.dpm_scheduler.timesteps:
            step_t = step_t.to(self.teacher.device)
            model_t = torch.round(step_t).long()[None]
            timesteps.append(int(model_t.item()))
            sparse = x_full.sparse()
            noise_cond = self.teacher.forward(x_full, sparse, x_cond, model_t)
            noise_uncond = self.teacher.forward(x_full, sparse, x_uncond, model_t)
            estimated_noise = noise_uncond + self.teacher.w_uncond * (noise_cond - noise_uncond)
            previous = self.teacher.dpm_scheduler.step(
                estimated_noise,
                step_t,
                x_full.F.reshape(1, -1, 3),
            ).prev_sample
            x_full = self.teacher.points_to_tensor(previous)
            states.append(
                x_full.F.reshape(1, -1, 3)[0].detach().cpu().numpy().astype(np.float32)
            )
            x_cond, x_uncond = self.teacher.reset_partial_pcd(x_cond)
            torch.cuda.empty_cache()

        final_raw = states[-1]
        final_post = self.teacher.postprocess_scan(final_raw, condition)
        return {
            "x_init": states[0],
            "states": np.stack(states, axis=0),
            "timesteps": np.asarray(timesteps, dtype=np.int64),
            "condition": condition[0].detach().cpu().numpy().astype(np.float32),
            "final_raw": final_raw.astype(np.float32),
            "final_post": final_post.astype(np.float32),
        }


def write_manifest_records(manifest_path: Path, records: list[dict]):
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in sorted(records, key=lambda item: (item["sequence"], item["frame"])):
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def load_manifest_records(manifest_path: Path) -> dict[tuple[str, str], dict]:
    if not manifest_path.exists():
        return {}
    records = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        records[(str(record["sequence"]).zfill(2), str(record["frame"]))] = record
    return records


def build_trajectory_teacher(spec: dict, worker_index: int, output_root: Path):
    if spec["name"] == "lidpm":
        return LiDPMTrajectoryTeacher(
            checkpoint=Path(spec["checkpoint"]),
            denoising_steps=spec["denoising_steps"],
            starting_point=spec["starting_point"],
            cond_weight=spec["cond_weight"],
            num_points=spec["num_points"],
            duplication_factor=spec["duplication_factor"],
            max_range=spec["max_range"],
            runtime_dir=output_root / ".teacher_runtime" / ("worker_%02d" % worker_index),
        )
    return LiDiffTrajectoryTeacher(
        diff_ckpt=Path(spec["checkpoint"]),
        refine_ckpt=Path(spec["refine_checkpoint"]),
        denoising_steps=spec["denoising_steps"],
        cond_weight=spec["cond_weight"],
        num_points=spec["num_points"],
        max_range=spec["max_range"],
        solver=spec["solver"],
    )


def validate_trajectory(path: Path, teacher_name: str, denoising_steps: int, num_points: int):
    with np.load(path) as data:
        required = {"x_init", "states", "timesteps", "final_raw", "final_post"}
        if teacher_name == "lidpm":
            required.add("condition")
        missing = required.difference(data.files)
        if missing:
            raise ValueError("Trajectory %s is missing %s" % (path, sorted(missing)))
        expected = (int(denoising_steps) + 1, int(num_points), 3)
        if tuple(data["states"].shape) != expected:
            raise ValueError(
                "Trajectory %s has states %s, expected %s"
                % (path, tuple(data["states"].shape), expected)
            )
        if tuple(data["timesteps"].shape) != (int(denoising_steps),):
            raise ValueError("Trajectory %s has an invalid timestep vector" % path)
        condition_shape = list(data["condition"].shape) if "condition" in data else None
        return list(data["states"].shape), condition_shape


def write_trajectory_atomic(path: Path, result: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "x_init": result["x_init"],
        "states": result["states"],
        "timesteps": result["timesteps"],
        "condition": result["condition"],
        "final_raw": result["final_raw"],
        "final_post": result["final_post"],
    }
    try:
        with temporary.open("wb") as handle:
            np.savez(handle, **payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def precompute_worker(
    worker_index: int,
    gpu_id: str | None,
    selected: list[tuple[int, str, Path]],
    teacher_spec: dict,
    seed: int,
    output_dir: str,
    overwrite: bool,
):
    configure_visible_gpus(gpu_id)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    print(
        "Trajectory worker binding: "
        f"worker={worker_index} pid={os.getpid()} gpu={gpu_id if gpu_id is not None else 'cpu'} "
        f"visible={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}",
        flush=True,
    )
    torch.manual_seed(seed + worker_index)
    np.random.seed(seed + worker_index)
    output_root = Path(output_dir)
    teacher = build_trajectory_teacher(teacher_spec, worker_index, output_root)
    records = []
    for global_index, seq, scan_path in selected:
        frame_id = scan_path.stem
        seq_out = output_root / f"seq_{seq}"
        seq_out.mkdir(parents=True, exist_ok=True)
        trajectory_path = seq_out / f"{frame_id}_trajectory.npz"

        if trajectory_path.exists() and not overwrite:
            states_shape, condition_shape = validate_trajectory(
                trajectory_path,
                teacher_spec["name"],
                teacher_spec["denoising_steps"],
                teacher_spec["num_points"],
            )
            records.append(
                {
                    "format_version": 2,
                    "teacher_name": teacher_spec["name"],
                    "index": global_index,
                    "sequence": seq,
                    "frame": frame_id,
                    "scan_path": str(scan_path),
                    "trajectory_path": str(trajectory_path.relative_to(output_root)),
                    "states_shape": states_shape,
                    "condition_shape": condition_shape,
                    "denoising_steps": teacher_spec["denoising_steps"],
                    "starting_point": teacher_spec["starting_point"],
                    "cond_weight": teacher_spec["cond_weight"],
                    "seed": seed + global_index,
                    "worker_index": worker_index,
                    "gpu": gpu_id,
                    "solver": teacher_spec["solver"],
                    "seconds": 0.0,
                    "skipped": True,
                }
            )
            continue

        frame_seed = seed + global_index
        torch.manual_seed(frame_seed)
        np.random.seed(frame_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(frame_seed)

        start = time.time()
        result = teacher.complete_scan_with_trajectory(load_scan(scan_path))
        elapsed = time.time() - start
        write_trajectory_atomic(trajectory_path, result)
        record = {
            "format_version": 2,
            "teacher_name": teacher_spec["name"],
            "index": global_index,
            "sequence": seq,
            "frame": frame_id,
            "scan_path": str(scan_path),
            "trajectory_path": str(trajectory_path.relative_to(output_root)),
            "states_shape": list(result["states"].shape),
            "condition_shape": list(result["condition"].shape),
            "denoising_steps": teacher_spec["denoising_steps"],
            "starting_point": teacher_spec["starting_point"],
            "cond_weight": teacher_spec["cond_weight"],
            "seed": frame_seed,
            "worker_index": worker_index,
            "gpu": gpu_id,
            "solver": teacher_spec["solver"],
            "seconds": elapsed,
        }
        records.append(record)
        print(f"Saved trajectory {seq}/{frame_id}: states={record['states_shape']} time={elapsed:.2f}s", flush=True)
    return records


@click.command()
@click.option(
    "--config",
    "config_path",
    default="configs/ctm_radius_attn_random_hybrid_dsm_reentry.yaml",
    show_default=True,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option("--teacher", "teacher_name", type=click.Choice(("lidiff", "lidpm")), default=None)
@click.option("--checkpoint", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option(
    "--diff-ckpt",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
)
@click.option(
    "--refine-ckpt",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
)
@click.option("--output-dir", type=click.Path(file_okay=False), default=None)
@click.option("--workers-per-gpu", type=int, default=1)
@click.option("--gpus", default=None, help="Comma-separated physical GPU ids; overrides trainer.gpus.")
@click.option("--sequences", default="08")
@click.option("--start-frame", type=int, default=0)
@click.option("--max-frames", type=int, default=None)
@click.option("--stride", type=int, default=1)
@click.option("--denoising-steps", "-T", type=int, default=None)
@click.option("--starting-point", type=int, default=None)
@click.option("--cond-weight", type=float, default=None)
@click.option("--duplication-factor", type=int, default=None)
@click.option("--num-points", type=int, default=None)
@click.option("--max-range", type=float, default=None)
@click.option("--seed", type=int, default=42)
@click.option("--overwrite", is_flag=True)
@click.option("--solver", type=click.Choice(TEACHER_SOLVERS), default="sde_dpmpp_multistep_order2", show_default=True)
def main(
    config_path: str,
    teacher_name: str | None,
    checkpoint: str | None,
    diff_ckpt: str | None,
    refine_ckpt: str | None,
    output_dir: str | None,
    workers_per_gpu: int,
    gpus: str | None,
    sequences: str,
    start_frame: int,
    max_frames: int | None,
    stride: int,
    denoising_steps: int | None,
    starting_point: int | None,
    cond_weight: float | None,
    duplication_factor: int | None,
    num_points: int | None,
    max_range: float | None,
    seed: int,
    overwrite: bool,
    solver: str,
):
    config = load_config(config_path)
    semantic_kitti = str(config.path(config.paths.semantic_kitti_root))
    lidiff_root = config.path(config.paths.lidiff_root)
    lidpm_root = config.path(config.paths.lidpm_root)
    os.environ["LIDIFF_ROOT"] = str(lidiff_root)
    os.environ["LIDPM_ROOT"] = str(lidpm_root)
    teacher_name = teacher_name or config.teacher.name
    denoising_steps = denoising_steps or config.teacher.denoising_steps
    starting_point = starting_point or config.teacher.starting_point
    cond_weight = config.teacher.cond_weight if cond_weight is None else cond_weight
    duplication_factor = duplication_factor or config.teacher.duplication_factor
    num_points = num_points or config.data.num_points
    max_range = max_range or config.data.max_range
    if teacher_name == "lidpm":
        checkpoint = checkpoint or config.teacher.checkpoint
        if not checkpoint:
            checkpoint = str(lidpm_root / "checkpoints/pretrained/lidpm_diffusion.ckpt")
        refine_ckpt = None
    else:
        checkpoint = checkpoint or diff_ckpt or config.teacher.checkpoint
        checkpoint = checkpoint or str(lidiff_root / "lidiff/checkpoints/diff_net.ckpt")
        refine_ckpt = refine_ckpt or config.teacher.refine_checkpoint
        refine_ckpt = refine_ckpt or str(lidiff_root / "lidiff/checkpoints/refine_net.ckpt")
    output_dir = output_dir or str(config.path(config.paths.artifacts) / config.data.trajectory_dir)
    teacher_spec = {
        "name": teacher_name,
        "checkpoint": str(checkpoint),
        "refine_checkpoint": str(refine_ckpt) if refine_ckpt else None,
        "denoising_steps": int(denoising_steps),
        "starting_point": int(starting_point),
        "cond_weight": float(cond_weight),
        "duplication_factor": int(duplication_factor),
        "num_points": int(num_points),
        "max_range": float(max_range),
        "solver": solver,
    }
    gpu_ids = configure_visible_gpus(gpus if gpus is not None else config.trainer.gpus)
    selected = select_scan_paths(Path(semantic_kitti) / "dataset" / "sequences", parse_sequences(sequences), start_frame, max_frames, stride)
    if not selected:
        raise ValueError("No scans selected for trajectory precomputation.")

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    precompute_config = {
                "format_version": 2,
                "teacher": teacher_spec,
                "semantic_kitti": semantic_kitti,
                "sequences": parse_sequences(sequences),
                "seed": seed,
            }
    config_record_path = output_root / "precompute_config.yaml"
    if config_record_path.exists() and not overwrite:
        existing = yaml.safe_load(config_record_path.read_text(encoding="utf-8"))
        if existing != precompute_config:
            raise ValueError(
                "Output directory was created with different settings: %s" % config_record_path
            )
    config_record_path.write_text(
        yaml.safe_dump(precompute_config, sort_keys=True), encoding="utf-8"
    )

    worker_gpus = gpu_ids or [None]
    worker_count = max(1, len(worker_gpus) * int(workers_per_gpu))
    shards = shard_selected(selected, worker_count)
    ctx = mp.get_context("spawn")
    futures = []
    with ProcessPoolExecutor(max_workers=len(shards), mp_context=ctx) as executor:
        for worker_index, shard in enumerate(shards):
            gpu_id = worker_gpus[worker_index % len(worker_gpus)]
            futures.append(
                executor.submit(
                    precompute_worker,
                    worker_index,
                    gpu_id,
                    shard,
                    teacher_spec,
                    seed,
                    output_dir,
                    overwrite,
                )
            )

    prior = load_manifest_records(output_root / "manifest.jsonl")
    for future in futures:
        for record in future.result():
            prior[(str(record["sequence"]).zfill(2), str(record["frame"]))] = record
    write_manifest_records(output_root / "manifest.jsonl", list(prior.values()))
    print(f"Wrote trajectory manifest with {len(prior)} records: {output_root / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
