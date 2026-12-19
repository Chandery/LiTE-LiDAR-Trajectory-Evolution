"""Reproduce the paper's SemanticKITTI sequence-08 numbers for a LiTE checkpoint.

Protocol (as in the paper):
* every frame of the sequence, LiDiff's dynamic-object filtering of the input;
* ground truth = full visible map within 50 m, -4 m < z < 4.4 m, restricted to
  10 m viewpoint voxels of the raw scan (LiDiff ``eval_path.py``);
* CD = mean of the two directional Chamfer terms, JSD on BEV histograms,
  EMD on 64 sampled points, voxel IoU accumulated over all frames;
* "raw" = LiTE output after LiDiff post-processing, "refined" (†) = raw output
  passed through the fixed LiDiff refiner.

No teacher checkpoint or teacher trajectory is loaded.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import click
import numpy as np

VOXEL_SIZES = (0.5, 0.2, 0.1)


def parse_calibration(path: Path) -> dict:
    calibration = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        key, content = line.strip().split(":")
        values = np.asarray([float(value) for value in content.split()], dtype=np.float64)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :4] = values.reshape(3, 4)
        calibration[key] = matrix
    return calibration


def load_poses(sequence_dir: Path) -> List[np.ndarray]:
    transform = parse_calibration(sequence_dir / "calib.txt")["Tr"]
    inverse = np.linalg.inv(transform)
    poses = []
    for line in (sequence_dir / "poses.txt").read_text().splitlines():
        values = np.asarray([float(value) for value in line.split()], dtype=np.float64)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :4] = values.reshape(3, 4)
        poses.append(inverse @ pose @ transform)
    return poses


def map_in_frame(sequence_map: np.ndarray, pose: np.ndarray, max_range: float) -> np.ndarray:
    points = sequence_map[np.linalg.norm(sequence_map - pose[:3, 3], axis=1) < float(max_range)]
    homogeneous = np.concatenate((points, np.ones((len(points), 1), dtype=points.dtype)), axis=1)
    return (homogeneous @ np.linalg.inv(pose).T)[:, :3]


def visible_ground_truth(local_map: np.ndarray, raw_scan: np.ndarray, max_range: float) -> np.ndarray:
    import open3d as o3d

    ground_truth = local_map[(local_map[:, 2] > -4.0) & (local_map[:, 2] < 4.4)]
    scan = raw_scan[np.linalg.norm(raw_scan, axis=1) < float(max_range)]
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(scan.astype(np.float64))
    grid = o3d.geometry.VoxelGrid.create_from_point_cloud(cloud, voxel_size=10.0)
    included = np.asarray(grid.check_if_included(
        o3d.utility.Vector3dVector(ground_truth.astype(np.float64))), dtype=bool)
    return ground_truth[included].astype(np.float32)


def measure(cloud: np.ndarray, gt: np.ndarray, max_range: float, seed: int, workers: int) -> dict:
    import open3d as o3d
    from lidiff.utils.histogram_metrics import compute_hist_metrics

    from lite.runtime.metrics import directional_chamfer, filter_range, paper_emd_distance, voxel_occupancy_stats

    if len(filter_range(cloud, max_range)) == 0:
        return {"failed": True}
    pred_to_gt, gt_to_pred = directional_chamfer(cloud, gt, max_range, workers=workers)
    prediction = o3d.geometry.PointCloud()
    reference = o3d.geometry.PointCloud()
    prediction.points = o3d.utility.Vector3dVector(filter_range(cloud, max_range).astype(np.float64))
    reference.points = o3d.utility.Vector3dVector(filter_range(gt, max_range).astype(np.float64))
    counts = voxel_occupancy_stats(cloud, gt, max_range, VOXEL_SIZES)
    return {
        "failed": False,
        "cd": (pred_to_gt + gt_to_pred) / 2.0,
        "jsd_bev": float(compute_hist_metrics(reference, prediction, bev=True)),
        "emd": paper_emd_distance(cloud, gt, max_range, 64, seed),
        "iou_counts": {str(size): [int(v) for v in value] for size, value in counts.items()},
    }


def _worker(rank: int, args: dict) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args["gpus"][rank])
    import torch

    from lite.config import load_config

    config = load_config(args["config"], list(args["overrides"]))
    os.environ["LIDIFF_ROOT"] = str(config.path(config.paths.lidiff_root))
    from lite.compat import ensure_lidiff_on_path

    ensure_lidiff_on_path()
    from lite.inference import LiDiffRefiner, LiTECompleter, complete_scan

    device = torch.device("cuda:0")
    completer = LiTECompleter(config, args["checkpoint"], device)
    refiner = LiDiffRefiner(args["refine_checkpoint"], config.data.resolution, device)
    max_range = float(config.data.max_range)
    sequence_dir = Path(args["semantic_kitti_root"]) / "dataset" / "sequences" / args["sequence"]
    scans = sorted((sequence_dir / "velodyne").glob("*.bin"))
    if args["max_frames"]:
        scans = scans[: int(args["max_frames"])]
    sequence_map = np.load(sequence_dir / "map_clean.npy")
    poses = load_poses(sequence_dir)
    records = Path(args["output_dir"]) / "records"
    records.mkdir(parents=True, exist_ok=True)
    executor = ThreadPoolExecutor(max_workers=2)
    for index in range(rank, len(scans), len(args["gpus"])):
        frame = scans[index].stem
        target = records / (frame + ".json")
        if target.exists():
            continue
        seed = int(args["seed_base"]) + index
        raw_scan = np.fromfile(scans[index], dtype=np.float32).reshape(-1, 4)[:, :3]
        labels = np.fromfile(sequence_dir / "labels" / (frame + ".label"), dtype=np.uint32)
        local_map = map_in_frame(sequence_map, poses[index], max_range)
        reference = None
        if args["stats"] == "reference":
            reference = local_map[local_map[:, 2] > -4.0]
        outputs = complete_scan(completer, raw_scan, list(args["steps"]), labels, refiner, seed, reference)
        gt = visible_ground_truth(local_map, raw_scan, max_range)
        futures = []
        for steps in args["steps"]:
            for variant, key in (("raw", "step_%d" % steps), ("refined", "step_%d_refined" % steps)):
                future = executor.submit(measure, outputs[key], gt, max_range, seed + steps * 100,
                                         config.loss.nearest_neighbor_workers)
                futures.append(({"frame": frame, "steps": steps, "variant": variant}, future))
        rows = [dict(base, **future.result()) for base, future in futures]
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(rows) + "\n")
        os.replace(str(temporary), str(target))
        print("[gpu %s] %s done" % (args["gpus"][rank], frame), flush=True)
        torch.cuda.empty_cache()
    executor.shutdown(wait=True)


def summarize(output_dir: Path) -> List[dict]:
    groups = {}
    for path in sorted((output_dir / "records").glob("*.json")):
        for row in json.loads(path.read_text()):
            groups.setdefault((row["steps"], row["variant"]), []).append(row)
    summary = []
    for (steps, variant), rows in sorted(groups.items()):
        ok = [row for row in rows if not row["failed"]]
        result = {"steps": steps, "variant": variant, "frames": len(rows), "failed": len(rows) - len(ok)}
        for name in ("cd", "jsd_bev", "emd"):
            result[name] = float(np.mean([row[name] for row in ok])) if ok else float("nan")
        for size in VOXEL_SIZES:
            intersection = sum(row["iou_counts"][str(size)][0] for row in ok)
            union = sum(row["iou_counts"][str(size)][1] for row in ok)
            result["iou_" + ("%g" % size).replace(".", "p")] = 100.0 * intersection / max(union, 1)
        summary.append(result)
    lines = ["| steps | output | frames | CD | JSD | EMD | IoU 0.5 | IoU 0.2 | IoU 0.1 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        lines.append("| {steps} | {variant} | {frames} | {cd:.4f} | {jsd_bev:.4f} | {emd:.2f} | "
                     "{iou_0p5:.2f} | {iou_0p2:.2f} | {iou_0p1:.2f} |".format(**row))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return summary


@click.command()
@click.option("--config", "config_path", default="configs/lite_stage2.yaml", show_default=True,
              type=click.Path(exists=True, dir_okay=False))
@click.option("--set", "overrides", multiple=True)
@click.option("--checkpoint", default="checkpoints/lite.ckpt", show_default=True,
              type=click.Path(exists=True, dir_okay=False))
@click.option("--refine-checkpoint", required=True, type=click.Path(exists=True, dir_okay=False),
              help="LiDiff refine_net.ckpt.")
@click.option("--semantic-kitti-root", default=None, help="Defaults to paths.semantic_kitti_root.")
@click.option("--sequence", default="08", show_default=True)
@click.option("--steps", default="4", show_default=True, help="Comma-separated numbers of LiTE transitions.")
@click.option("--stats", type=click.Choice(["reference", "scan"]), default="reference", show_default=True,
              help="Source of the per-frame mean/std: LiDiff's full-map reference (paper protocol) or the scan.")
@click.option("--gpus", default="0", show_default=True, help="Comma-separated GPU ids, one worker each.")
@click.option("--max-frames", default=None, type=int, help="Evaluate only the first N frames.")
@click.option("--seed-base", default=842, show_default=True, type=int)
@click.option("--output-dir", default="outputs/benchmark_seq08", show_default=True, type=click.Path(file_okay=False))
def main(
    config_path: str,
    overrides: Tuple[str, ...],
    checkpoint: str,
    refine_checkpoint: str,
    semantic_kitti_root: Optional[str],
    sequence: str,
    steps: str,
    stats: str,
    gpus: str,
    max_frames: Optional[int],
    seed_base: int,
    output_dir: str,
) -> None:
    """Run the sequence-level SemanticKITTI benchmark (resumable)."""
    from lite.config import load_config

    config = load_config(config_path, list(overrides))
    args = {
        "config": config_path,
        "overrides": list(overrides),
        "checkpoint": str(Path(checkpoint).resolve()),
        "refine_checkpoint": str(Path(refine_checkpoint).resolve()),
        "semantic_kitti_root": semantic_kitti_root or str(config.path(config.paths.semantic_kitti_root)),
        "sequence": str(sequence).zfill(2),
        "steps": [int(value) for value in steps.split(",")],
        "stats": stats,
        "gpus": [int(value) for value in gpus.split(",")],
        "max_frames": max_frames,
        "seed_base": seed_base,
        "output_dir": str(Path(output_dir).resolve()),
    }
    Path(args["output_dir"]).mkdir(parents=True, exist_ok=True)
    (Path(args["output_dir"]) / "benchmark_args.json").write_text(json.dumps(args, indent=2) + "\n")
    context = mp.get_context("spawn")
    workers = [context.Process(target=_worker, args=(rank, args)) for rank in range(len(args["gpus"]))]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
        if worker.exitcode:
            raise click.ClickException("benchmark worker failed with exit code %s" % worker.exitcode)
    summarize(Path(args["output_dir"]))
