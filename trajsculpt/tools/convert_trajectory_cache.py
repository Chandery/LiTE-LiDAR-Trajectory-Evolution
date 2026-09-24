from __future__ import annotations

import json
import time
from pathlib import Path

import click
import numpy as np

from trajsculpt.data.trajectories import load_trajectory_manifest, sidecar_path


def write_sidecar_array(path: Path, array: np.ndarray, overwrite: bool) -> bool:
    if path.exists() and not overwrite:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(array))
    return True


@click.command()
@click.option("--trajectory-dir", type=click.Path(file_okay=False), default="artifacts/teacher_trajectories/lidiff_T50")
@click.option("--max-records", type=int, default=None, help="Optional smoke limit.")
@click.option("--overwrite", is_flag=True)
def main(trajectory_dir: str, max_records: int | None, overwrite: bool):
    """Create mmap-friendly CTM trajectory sidecars from existing .npz files."""

    root = Path(trajectory_dir)
    records = list(load_trajectory_manifest(root).values())
    if max_records is not None:
        records = records[: int(max_records)]
    if not records:
        raise ValueError(f"No trajectory records found under {root}")

    total_seconds = 0.0
    written = 0
    skipped = 0
    for idx, record in enumerate(records, start=1):
        trajectory_path = Path(record["trajectory_path"])
        if not trajectory_path.is_absolute() and not trajectory_path.exists():
            trajectory_path = root / trajectory_path

        start = time.time()
        with np.load(trajectory_path) as data:
            outputs = {
                "states": np.asarray(data["states"], dtype=np.float32),
                "timesteps": np.asarray(data["timesteps"], dtype=np.int64),
                "final_raw": np.asarray(data["final_raw"], dtype=np.float32),
            }
        changed = False
        for suffix, array in outputs.items():
            changed = write_sidecar_array(sidecar_path(trajectory_path, suffix), array, overwrite) or changed
        elapsed = time.time() - start
        total_seconds += elapsed
        if changed:
            written += 1
            status = "wrote"
        else:
            skipped += 1
            status = "skip"
        print(
            json.dumps(
                {
                    "idx": idx,
                    "total": len(records),
                    "status": status,
                    "trajectory": str(trajectory_path),
                    "seconds": round(elapsed, 3),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    print(
        json.dumps(
            {
                "records": len(records),
                "written": written,
                "skipped": skipped,
                "seconds": round(total_seconds, 3),
                "trajectory_dir": str(root),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
