from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np

from trajsculpt.data.trajectories import load_trajectory_manifest, sidecar_path


@click.command()
@click.option("--trajectory-dir", type=click.Path(file_okay=False), default="artifacts/teacher_trajectories/lidiff_T50")
@click.option("--output", type=click.Path(dir_okay=False), default=None)
@click.option("--max-abs", type=float, default=200.0)
def main(trajectory_dir: str, output: str | None, max_abs: float):
    root = Path(trajectory_dir)
    records = load_trajectory_manifest(root)
    report = []
    bad = []
    for (seq, frame), record in sorted(records.items()):
        trajectory_path = Path(record["trajectory_path"])
        states_path = sidecar_path(trajectory_path, "states")
        if states_path.exists():
            states = np.load(states_path, mmap_mode="r")
            max_value = float(np.nanmax(np.abs(states)))
            finite = bool(np.isfinite(states).all())
            shape = list(states.shape)
        else:
            with np.load(trajectory_path) as data:
                states = np.asarray(data["states"], dtype=np.float32)
                max_value = float(np.nanmax(np.abs(states)))
                finite = bool(np.isfinite(states).all())
                shape = list(states.shape)
        item = {
            "sequence": seq,
            "frame": frame,
            "trajectory_path": str(trajectory_path),
            "states_shape": shape,
            "finite": finite,
            "max_abs": max_value,
            "valid": bool(finite and max_value <= float(max_abs)),
        }
        report.append(item)
        if not item["valid"]:
            bad.append(item)

    summary = {
        "trajectory_dir": str(root),
        "max_abs_threshold": float(max_abs),
        "total": len(report),
        "valid": len(report) - len(bad),
        "invalid": len(bad),
        "records": report,
    }
    bad = sorted(bad, key=lambda item: item["max_abs"], reverse=True)
    output_path = Path(output) if output else root / "trajectory_quality.json"
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output_path),
                "total": summary["total"],
                "valid": summary["valid"],
                "invalid": summary["invalid"],
                "worst": bad[:10],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
