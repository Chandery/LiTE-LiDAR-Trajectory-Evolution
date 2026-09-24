from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from trajsculpt.config import ProjectConfig, write_run_manifest
from trajsculpt.data.trajectories import (
    CTMTrajectoryDataModule,
    load_ctm_final_raw,
    load_ctm_states_and_timesteps,
    resolve_sanitize_radius,
)
from trajsculpt.runtime.gpu import configure_visible_gpus
from trajsculpt.runtime.metrics import (
    DEFAULT_IOU_VOXEL_SIZES,
    chamfer_distance,
    cloud_metrics,
    directional_distance_statistics,
    geometry_statistics,
    voxel_distribution_statistics,
    voxel_occupancy_stats,
    voxel_size_label,
)
from trajsculpt.runtime.rollout import rollout, trajectory_schedule


def save_bev_geometry_overlay(
    path: Path,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    teacher: np.ndarray,
    geometry: Optional[dict] = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from scipy.spatial import cKDTree

    figure, axis = plt.subplots(figsize=(10, 10), dpi=160)
    for points, color, label, size in (
        (ground_truth, "#248f3d", "GT", 0.12),
        (teacher, "#2864dc", "Teacher", 0.12),
        (prediction, "#e5322d", "Prediction", 0.14),
    ):
        stride = max(1, len(points) // 40000)
        sampled = points[::stride]
        axis.scatter(sampled[:, 0], sampled[:, 1], s=size, c=color, label=label, alpha=0.5, rasterized=True)
    if geometry is not None:
        keypoints = np.asarray(geometry["keypoints"])
        _, indices = cKDTree(prediction).query(keypoints, k=1)
        representatives = prediction[indices]
        edge_index = np.asarray(geometry["edge_index"], dtype=np.int64)
        edge_valid = np.asarray(geometry["edge_valid"], dtype=np.bool_)
        target_length = np.asarray(geometry["edge_length"])
        predicted_length = np.linalg.norm(
            representatives[edge_index[:, 0]] - representatives[edge_index[:, 1]], axis=1
        )
        relative_error = np.abs(predicted_length - target_length) / np.maximum(target_length, 0.05)
        segments = representatives[edge_index[edge_valid]][:, :, :2]
        collection = LineCollection(
            segments, array=relative_error[edge_valid], cmap="magma", linewidths=0.35, alpha=0.75
        )
        axis.add_collection(collection)
        axis.scatter(keypoints[:, 0], keypoints[:, 1], s=3.0, c="#ffd400", marker="x", label="GT keypoints")
        figure.colorbar(collection, ax=axis, fraction=0.035, label="edge relative error")
    axis.set_aspect("equal")
    axis.set_xlim(-50, 50)
    axis.set_ylim(-50, 50)
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.legend(markerscale=5, loc="upper right")
    axis.set_title("Fixed-view BEV geometry comparison")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def evaluate_checkpoint(
    config: ProjectConfig,
    checkpoint: str,
    split: str = "validation",
    output_dir: Optional[str] = None,
    max_batches: Optional[int] = None,
    steps: Optional[List[int]] = None,
) -> Path:
    configure_visible_gpus(config.trainer.gpus)
    os.environ["LIDIFF_ROOT"] = config.paths.lidiff_root
    os.environ["LIDPM_ROOT"] = config.paths.lidpm_root
    from trajsculpt.training.module import CTMDistillationModule

    if not torch.cuda.is_available():
        raise RuntimeError("CTM evaluation requires a visible CUDA device")
    device = torch.device("cuda:0")
    model = CTMDistillationModule.load_from_checkpoint(checkpoint, config=config, map_location=device)
    model.to(device).eval()
    data = CTMTrajectoryDataModule(config.to_legacy_dict())
    loader = data.standalone_eval_dataloader(split)

    base = Path(output_dir) if output_dir else config.path(config.paths.outputs) / "evaluation"
    run_dir = base / datetime.now().strftime("%Y%m%d_%H%M%S")
    write_run_manifest(config, run_dir)
    requested_steps = steps or config.eval.compare_steps
    batch_limit = max_batches if max_batches is not None else config.eval.max_batches
    planned_frames = len(loader) if batch_limit is None else min(len(loader), batch_limit)
    print(
        "Evaluation started: "
        f"split={split} frames={planned_frames} steps={requested_steps} "
        f"model_source={config.eval.model_source} save_ply={config.eval.save_ply}",
        flush=True,
    )
    print(f"Checkpoint: {Path(checkpoint).resolve()}", flush=True)
    print(f"Output: {run_dir.resolve()}", flush=True)
    records = []
    iou_totals = {}

    def add_voxel_iou_metrics(record, prefix, prediction, reference):
        counts = voxel_occupancy_stats(prediction, reference, config.data.max_range)
        for voxel_size, (intersection, union, pred_occupied, ref_occupied) in counts.items():
            key = "%s_voxel_iou_%s_percent" % (prefix, voxel_size_label(voxel_size))
            record[key] = 100.0 * intersection / union if union else float("nan")
            record[key.replace("_iou_", "_precision_")] = 100.0 * intersection / pred_occupied if pred_occupied else float("nan")
            record[key.replace("_iou_", "_recall_")] = 100.0 * intersection / ref_occupied if ref_occupied else float("nan")
            total = iou_totals.setdefault(key, [0, 0, 0, 0])
            total[0] += intersection
            total[1] += union
            total[2] += pred_occupied
            total[3] += ref_occupied

    def format_voxel_ious(record, prefix):
        return "/".join(
            "%.2f" % record["%s_voxel_iou_%s_percent" % (prefix, voxel_size_label(size))]
            for size in DEFAULT_IOU_VOXEL_SIZES
        )

    for batch_index, batch in enumerate(loader):
        if batch_limit is not None and batch_index >= batch_limit:
            break
        trajectory_path = batch["trajectory_path"][0]
        states, timesteps = load_ctm_states_and_timesteps(
            trajectory_path,
            config.data.use_state_mmap,
            sanitize_radius=resolve_sanitize_radius(config.to_legacy_dict()),
            require_sanitized=config.data.state_sanitize_required,
        )
        teacher = load_ctm_final_raw(
            trajectory_path,
            config.data.use_state_mmap,
            sanitize_radius=resolve_sanitize_radius(config.to_legacy_dict()),
            require_sanitized=config.data.state_sanitize_required,
        )
        ground_truth = batch["pcd_full"][0].numpy()
        start = torch.from_numpy(np.asarray(states[0], dtype=np.float32)[None]).to(device)
        runtime_batch = {
            "pcd_part": batch["pcd_part"].to(device),
            "mean": batch["mean"].to(device),
            "std": batch["std"].to(device),
            # Exact recurrent rollouts resolve micro-transitions from the
            # cached trajectory schedule; standalone eval must forward it.
            "trajectory_state_timesteps": batch["trajectory_state_timesteps"].to(device),
        }
        filename = Path(batch["filename"][0])
        sequence, frame = filename.parent.parent.name, filename.stem
        frame_dir = run_dir / ("seq_" + sequence)
        frame_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[eval {batch_index + 1}/{planned_frames}] seq={sequence} frame={frame} running...",
            flush=True,
        )
        np.save(frame_dir / (frame + "_teacher.npy"), teacher.astype(np.float32))
        np.save(frame_dir / (frame + "_gt.npy"), ground_truth.astype(np.float32))
        if config.eval.save_ply:
            import open3d as o3d

            for name, points in (("teacher", teacher), ("gt", ground_truth)):
                cloud = o3d.geometry.PointCloud()
                cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
                o3d.io.write_point_cloud(str(frame_dir / ("%s_%s.ply" % (frame, name))), cloud)
        record = {"sequence": sequence, "frame": frame, "trajectory_path": str(trajectory_path)}
        record["teacher_gt_chamfer"] = chamfer_distance(
            teacher,
            ground_truth,
            config.data.max_range,
            workers=config.loss.nearest_neighbor_workers,
        )
        add_voxel_iou_metrics(record, "teacher_gt", teacher, ground_truth)
        for sample_steps in requested_steps:
            state_indices, schedule = trajectory_schedule(timesteps, states.shape[0], sample_steps)

            def predict(value, t_index, s_index):
                if config.eval.model_source == "target":
                    return model.target_forward(value, t_index, s_index, runtime_batch)
                return model(value, t_index, s_index, runtime_batch)

            start_time = time.time()
            prediction = rollout(start.clone(), schedule, predict)[0].cpu().numpy().astype(np.float32)
            elapsed = time.time() - start_time
            np.save(frame_dir / ("%s_student_%dstep.npy" % (frame, sample_steps)), prediction)
            if config.eval.save_ply:
                import open3d as o3d

                cloud = o3d.geometry.PointCloud()
                cloud.points = o3d.utility.Vector3dVector(prediction.astype(np.float64))
                o3d.io.write_point_cloud(
                    str(frame_dir / ("%s_student_%dstep.ply" % (frame, sample_steps))),
                    cloud,
                )
            prefix = "step_%d" % sample_steps
            record[prefix + "_seconds"] = elapsed
            record[prefix + "_state_indices"] = state_indices
            base_seed = batch_index * 100000 + int(sample_steps) * 100 + 7
            for reference_name, reference in (
                ("teacher", teacher),
                ("gt", ground_truth),
            ):
                metrics = cloud_metrics(
                    prediction,
                    reference,
                    config.data.max_range,
                    workers=config.loss.nearest_neighbor_workers,
                    emd_points=config.eval.emd_points,
                    include_jsd=config.eval.jsd_bev,
                    # The paper-calibrated EMD protocol uses the same deterministic
                    # sampling seed for every reference at this frame/rollout step.
                    seed=base_seed,
                )
                for metric_name, value in metrics.items():
                    record["%s_%s_%s" % (prefix, reference_name, metric_name)] = value
                if reference_name == "gt":
                    for metric_name, value in directional_distance_statistics(
                        prediction,
                        reference,
                        config.data.max_range,
                        workers=config.loss.nearest_neighbor_workers,
                    ).items():
                        record["%s_gt_%s" % (prefix, metric_name.replace("/", "_"))] = value
                    for metric_name, value in voxel_distribution_statistics(
                        prediction, reference, config.data.max_range, 0.2
                    ).items():
                        record["%s_gt_%s" % (prefix, metric_name)] = value
                add_voxel_iou_metrics(
                    record,
                    "%s_%s" % (prefix, reference_name),
                    prediction,
                    reference,
                )
            if batch.get("geometry") is not None:
                geometry = {
                    name: value[0].numpy() for name, value in batch["geometry"].items()
                }
                for metric_name, value in geometry_statistics(
                    prediction, geometry, config.loss.nearest_neighbor_workers
                ).items():
                    record["%s_geometry_%s" % (prefix, metric_name)] = value
            if config.eval.save_ply:
                overlay_geometry = (
                    {name: value[0].numpy() for name, value in batch["geometry"].items()}
                    if batch.get("geometry") is not None
                    else None
                )
                save_bev_geometry_overlay(
                    frame_dir / ("%s_student_%dstep_bev.png" % (frame, sample_steps)),
                    prediction,
                    ground_truth,
                    teacher,
                    overlay_geometry,
                )
        records.append(record)
        (run_dir / "frames.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        progress = []
        for sample_steps in requested_steps:
            prefix = "step_%d" % sample_steps
            progress.append(
                "%dstep: %.2fs gt_chamfer=%.6f gt_iou[0.5/0.2/0.1m]=%s%% teacher_chamfer=%.6f"
                % (
                    sample_steps,
                    record[prefix + "_seconds"],
                    record[prefix + "_gt_chamfer"],
                    format_voxel_ious(record, prefix + "_gt"),
                    record[prefix + "_teacher_chamfer"],
                )
            )
        saved = f" ply={frame_dir.resolve()}" if config.eval.save_ply else ""
        print(
            f"[eval {batch_index + 1}/{planned_frames}] seq={sequence} frame={frame} done; "
            + "; ".join(progress)
            + saved,
            flush=True,
        )
        print(
            " " * 12
            + "teacher->gt: chamfer=%.6f iou[0.5/0.2/0.1m]=%s%%"
            % (record["teacher_gt_chamfer"], format_voxel_ious(record, "teacher_gt")),
            flush=True,
        )

    if not records:
        raise RuntimeError("Evaluation produced no records")
    numeric_keys = sorted(
        {
            key
            for record in records
            for key, value in record.items()
            if isinstance(value, (float, int)) and key != "frame"
        }
    )
    summary = {
        "frames": len(records),
        "checkpoint": str(Path(checkpoint).resolve()),
        "model_source": config.eval.model_source,
        "metrics": {
            key: float(np.mean([record[key] for record in records if key in record]))
            for key in numeric_keys
        },
        "voxel_iou_aggregation": "global intersection / global union (LiDiff protocol)",
    }
    for key, (intersection, union, pred_occupied, ref_occupied) in iou_totals.items():
        summary["metrics"][key] = 100.0 * intersection / union if union else float("nan")
        summary["metrics"][key.replace("_iou_", "_precision_")] = (
            100.0 * intersection / pred_occupied if pred_occupied else float("nan")
        )
        summary["metrics"][key.replace("_iou_", "_recall_")] = (
            100.0 * intersection / ref_occupied if ref_occupied else float("nan")
        )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    summary_parts = []
    for sample_steps in requested_steps:
        prefix = "step_%d" % sample_steps
        summary_parts.append(
            "%dstep: gt_chamfer=%.6f gt_iou[0.5/0.2/0.1m]=%s%% teacher_chamfer=%.6f"
            % (
                sample_steps,
                summary["metrics"][prefix + "_gt_chamfer"],
                format_voxel_ious(summary["metrics"], prefix + "_gt"),
                summary["metrics"][prefix + "_teacher_chamfer"],
            )
        )
    print("Evaluation summary: " + "; ".join(summary_parts), flush=True)
    print(
        "Teacher baseline: gt_chamfer=%.6f gt_iou[0.5/0.2/0.1m]=%s%%"
        % (
            summary["metrics"]["teacher_gt_chamfer"],
            format_voxel_ious(summary["metrics"], "teacher_gt"),
        ),
        flush=True,
    )
    print(
        f"Evaluation complete: frames={len(records)} summary={(run_dir / 'summary.json').resolve()}",
        flush=True,
    )
    return run_dir
