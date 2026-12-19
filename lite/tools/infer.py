"""Complete LiDAR scans with a released LiTE checkpoint (no teacher artifacts needed)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import click
import numpy as np


def write_ply(path: Path, points: np.ndarray) -> None:
    import open3d as o3d

    path.parent.mkdir(parents=True, exist_ok=True)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if not o3d.io.write_point_cloud(str(path), cloud):
        raise RuntimeError("failed to write %s" % path)


@click.command()
@click.option("--config", "config_path", default="configs/lite_stage2.yaml", show_default=True,
              type=click.Path(exists=True, dir_okay=False))
@click.option("--set", "overrides", multiple=True)
@click.option("--checkpoint", default="checkpoints/lite.ckpt", show_default=True,
              type=click.Path(exists=True, dir_okay=False))
@click.option("--scan", "scans", multiple=True, required=True, type=click.Path(exists=True, dir_okay=False),
              help="Input scan(s): KITTI .bin, .npy or .ply. Repeat for several scans.")
@click.option("--label", "labels", multiple=True, type=click.Path(exists=True, dir_okay=False),
              help="Optional SemanticKITTI .label per scan; removes dynamic objects as in LiDiff.")
@click.option("--steps", default="4", show_default=True, help="Comma-separated numbers of LiTE transitions.")
@click.option("--refine-checkpoint", default=None, type=click.Path(exists=True, dir_okay=False),
              help="LiDiff refine_net.ckpt; also writes refined (†) outputs.")
@click.option("--output-dir", default="outputs/inference", show_default=True, type=click.Path(file_okay=False))
@click.option("--seed", default=842, show_default=True, type=int)
@click.option("--gpu", default=0, show_default=True, type=int)
def main(
    config_path: str,
    overrides: Tuple[str, ...],
    checkpoint: str,
    scans: Tuple[str, ...],
    labels: Tuple[str, ...],
    steps: str,
    refine_checkpoint: Optional[str],
    output_dir: str,
    seed: int,
    gpu: int,
) -> None:
    """Complete one or more scans and write PLY files."""
    import os
    import time

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch

    from lite.config import load_config
    from lite.inference import LiDiffRefiner, LiTECompleter, complete_scan, load_scan

    if labels and len(labels) != len(scans):
        raise click.UsageError("give either no --label or one --label per --scan")
    if not torch.cuda.is_available():
        raise click.ClickException("LiTE inference requires a CUDA device")
    config = load_config(config_path, list(overrides))
    os.environ["LIDIFF_ROOT"] = str(config.path(config.paths.lidiff_root))
    device = torch.device("cuda:0")
    completer = LiTECompleter(config, checkpoint, device)
    refiner = LiDiffRefiner(refine_checkpoint, config.data.resolution, device) if refine_checkpoint else None
    requested = [int(value) for value in steps.split(",")]
    root = Path(output_dir)
    for index, scan_path in enumerate(scans):
        label = np.fromfile(labels[index], dtype=np.uint32) if labels else None
        started = time.perf_counter()
        outputs = complete_scan(completer, load_scan(scan_path), requested, label, refiner, seed)
        elapsed = time.perf_counter() - started
        stem = Path(scan_path).stem
        for name, points in outputs.items():
            write_ply(root / stem / ("%s.ply" % name), points)
        click.echo("%s: %s (%.2f s) -> %s" % (
            stem, ", ".join("%s=%d" % (k, len(v)) for k, v in outputs.items()), elapsed, root / stem))


@click.command("export-checkpoint")
@click.option("--source", required=True, type=click.Path(exists=True, dir_okay=False),
              help="Full Lightning training checkpoint.")
@click.option("--output", default="checkpoints/lite.ckpt", show_default=True, type=click.Path(dir_okay=False))
def export_checkpoint(source: str, output: str) -> None:
    """Strip a training checkpoint down to the EMA weights used for inference."""
    from lite.inference import export_inference_checkpoint

    info = export_inference_checkpoint(source, output)
    click.echo("wrote %s: %s" % (output, info))
