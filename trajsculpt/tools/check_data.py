from __future__ import annotations

from pathlib import Path

import click

from trajsculpt.config import load_config


@click.command()
@click.option(
    "--config",
    "config_path",
    default="configs/ctm_radius_attn_random_hybrid_dsm_reentry.yaml",
    show_default=True,
    type=click.Path(exists=True, dir_okay=False),
)
def main(config_path: str):
    config = load_config(config_path)
    root = config.path(config.paths.semantic_kitti_root)
    seq_root = root / "dataset" / "sequences"
    if not seq_root.is_dir():
        raise SystemExit(f"Missing SemanticKITTI sequences directory: {seq_root}")

    required_seqs = ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]
    missing = []
    missing_maps = []

    for seq in required_seqs:
        seq_dir = seq_root / seq
        for rel in ["velodyne", "labels"]:
            if not (seq_dir / rel).is_dir():
                missing.append(str(seq_dir / rel))
        for rel in ["calib.txt", "poses.txt"]:
            if not (seq_dir / rel).is_file():
                missing.append(str(seq_dir / rel))
        if not (seq_dir / "map_clean.npy").is_file():
            missing_maps.append(seq)

    if missing:
        print("Missing required SemanticKITTI files/directories:")
        for item in missing:
            print(f"  {item}")
        raise SystemExit(1)

    print(f"SemanticKITTI raw training layout found: {seq_root}")

    if missing_maps:
        print("LiDiff map_clean.npy targets are missing for sequences:")
        print("  " + ", ".join(missing_maps))
        print("Generate them with LiDiff map_from_scans.py before GT-target training.")
        raise SystemExit(2)

    print("LiDiff map_clean.npy targets found for all training sequences.")


if __name__ == "__main__":
    main()
