from __future__ import annotations

import json
import time
from pathlib import Path

import click
import numpy as np

from trajsculpt.config import load_config
from trajsculpt.data.trajectories import base_cache_path
from trajsculpt.tools.precompute_trajectory import parse_sequences
from trajsculpt.compat import ensure_lidiff_on_path

ensure_lidiff_on_path()

from lidiff.datasets.dataloader.SemanticKITTITemporal import TemporalKITTISet


def frame_id_from_path(path: str) -> str:
    return Path(path).stem


@click.command()
@click.option(
    "--config",
    "config_path",
    default="configs/ctm_radius_attn_random_hybrid_dsm_reentry.yaml",
    show_default=True,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option("--output-dir", type=click.Path(file_okay=False), default="artifacts/base_cache/semantic_kitti_180k_r50")
@click.option("--sequences", default="00-10")
@click.option("--max-frames", type=int, default=100, help="Frames per sequence.")
@click.option("--start-frame", type=int, default=0)
@click.option("--resolution", type=float, default=0.05)
@click.option("--num-points", type=int, default=180000)
@click.option("--max-range", type=float, default=50.0)
@click.option("--overwrite", is_flag=True)
def main(
    config_path: str,
    output_dir: str,
    sequences: str,
    max_frames: int,
    start_frame: int,
    resolution: float,
    num_points: int,
    max_range: float,
    overwrite: bool,
):
    """Cache deterministic LiDiff base dataset tensors for faster CTM training."""

    config = load_config(config_path)
    semantic_kitti = str(config.path(config.paths.semantic_kitti_root))
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    seqs = parse_sequences(sequences)
    total_written = 0
    total_skipped = 0
    total_seconds = 0.0

    for seq in seqs:
        dataset = TemporalKITTISet(
            data_dir=semantic_kitti,
            seqs=[seq],
            split="validation",
            resolution=resolution,
            num_points=num_points,
            max_range=max_range,
            dataset_norm=False,
            std_axis_norm=False,
        )
        end = min(len(dataset), int(start_frame) + int(max_frames))
        for dataset_idx in range(int(start_frame), end):
            frame = frame_id_from_path(dataset.points_datapath[dataset_idx])
            cache_path = base_cache_path(output_root, seq, frame)
            if cache_path.exists() and not overwrite:
                total_skipped += 1
                continue

            start = time.time()
            pcd_full, mean, std, pcd_part, filename = dataset[dataset_idx]
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_path,
                pcd_full=pcd_full.numpy().astype(np.float32),
                mean=mean.numpy().astype(np.float32),
                std=std.numpy().astype(np.float32),
                pcd_part=pcd_part.numpy().astype(np.float32),
                filename=str(filename),
            )
            elapsed = time.time() - start
            total_seconds += elapsed
            total_written += 1
            print(
                json.dumps(
                    {
                        "sequence": seq,
                        "frame": frame,
                        "cache": str(cache_path),
                        "seconds": round(elapsed, 3),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    print(
        json.dumps(
            {
                "output_dir": str(output_root),
                "written": total_written,
                "skipped": total_skipped,
                "seconds": round(total_seconds, 3),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
