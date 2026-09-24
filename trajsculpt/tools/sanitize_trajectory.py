from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import click
import numpy as np

from trajsculpt.data.trajectories import (
    format_sanitize_radius,
    load_trajectory_manifest,
    sanitized_sidecar_suffix,
    sidecar_path,
)


def load_states(trajectory_path: Path) -> np.ndarray:
    states_path = sidecar_path(trajectory_path, "states")
    if states_path.exists():
        return np.load(states_path, mmap_mode="r")
    with np.load(trajectory_path) as data:
        return np.asarray(data["states"], dtype=np.float32)


def resolve_trajectory_path(root: Path, raw_path: str | Path) -> Path:
    trajectory_path = Path(raw_path)
    if not trajectory_path.is_absolute() and not trajectory_path.exists():
        trajectory_path = root / trajectory_path
    return trajectory_path


def build_particle_index(
    states: np.ndarray,
    radius: float,
    min_valid_particles: int,
    seed: int,
) -> tuple[np.ndarray | None, int]:
    if states.ndim != 3 or states.shape[-1] != 3:
        raise ValueError(f"Expected states=[T,N,3], got {states.shape}")
    valid = np.isfinite(states).all(axis=(0, 2))
    valid &= (np.linalg.norm(states, axis=2) <= float(radius)).all(axis=0)
    valid_indices = np.flatnonzero(valid)
    valid_count = int(valid_indices.shape[0])
    if valid_count < int(min_valid_particles):
        return None, valid_count

    n_points = int(states.shape[1])
    if valid_count >= n_points:
        return valid_indices[:n_points], valid_count

    rng = np.random.default_rng(seed)
    extra = rng.choice(valid_indices, size=n_points - valid_count, replace=True)
    particle_index = np.concatenate([valid_indices, extra])
    rng.shuffle(particle_index)
    return particle_index.astype(np.int64), valid_count


def sanitize_record(
    root: Path,
    record: dict,
    radius: float,
    min_valid_particles: int,
    seed: int,
    overwrite: bool,
    dry_run: bool,
) -> dict:
    trajectory_path = resolve_trajectory_path(root, record["trajectory_path"])
    states = load_states(trajectory_path)
    states_suffix = sanitized_sidecar_suffix("states", radius)
    final_raw_suffix = sanitized_sidecar_suffix("final_raw", radius)
    states_out = sidecar_path(trajectory_path, states_suffix)
    final_raw_out = sidecar_path(trajectory_path, final_raw_suffix)

    start = time.time()
    particle_index, valid_particles = build_particle_index(
        states=states,
        radius=radius,
        min_valid_particles=min_valid_particles,
        seed=seed,
    )
    elapsed = time.time() - start

    item = {
        "sequence": str(record["sequence"]).zfill(2),
        "frame": str(record["frame"]),
        "trajectory_path": str(trajectory_path),
        "states_shape": list(states.shape),
        "radius": float(radius),
        "min_valid_particles": int(min_valid_particles),
        "valid_particles": int(valid_particles),
        "output_particles": int(states.shape[1]),
        "duplicate_particles": int(max(0, states.shape[1] - valid_particles)),
        "valid": particle_index is not None,
        "states_sanitized_path": str(states_out),
        "final_raw_sanitized_path": str(final_raw_out),
        "seconds": round(elapsed, 3),
    }
    if particle_index is None:
        item["status"] = "drop"
        return item

    if states_out.exists() and final_raw_out.exists() and not overwrite:
        item["status"] = "skip"
        return item

    if not dry_run:
        sanitized = np.asarray(states[:, particle_index, :], dtype=np.float32)
        np.save(states_out, sanitized)
        np.save(final_raw_out, sanitized[-1])
    item["status"] = "write" if not dry_run else "dry_run"
    return item


def sanitize_task(arguments) -> dict:
    return sanitize_record(**arguments)


@click.command()
@click.option("--trajectory-dir", type=click.Path(file_okay=False), default="artifacts/teacher_trajectories/lidiff_T50")
@click.option("--output", type=click.Path(dir_okay=False), default=None)
@click.option("--radius", type=float, default=80.0)
@click.option("--min-valid-particles", type=int, default=120000)
@click.option("--seed", type=int, default=20260513)
@click.option("--max-records", type=int, default=None, help="Optional smoke limit.")
@click.option("--workers", type=int, default=1, show_default=True)
@click.option("--overwrite", is_flag=True)
@click.option("--dry-run", is_flag=True)
def main(
    trajectory_dir: str,
    output: str | None,
    radius: float,
    min_valid_particles: int,
    seed: int,
    max_records: int | None,
    workers: int,
    overwrite: bool,
    dry_run: bool,
):
    """Create fixed-size sanitized CTM trajectory sidecars by particle resampling."""

    root = Path(trajectory_dir)
    records = list(load_trajectory_manifest(root).values())
    if max_records is not None:
        records = records[: int(max_records)]
    if not records:
        raise ValueError(f"No trajectory records found under {root}")

    tasks = [
        {
            "root": root,
            "record": record,
            "radius": radius,
            "min_valid_particles": min_valid_particles,
            "seed": seed + idx,
            "overwrite": overwrite,
            "dry_run": dry_run,
        }
        for idx, record in enumerate(records)
    ]
    if int(workers) > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as executor:
            results = executor.map(sanitize_task, tasks)
            report = list(results)
    else:
        report = [sanitize_task(task) for task in tasks]

    for idx, item in enumerate(report):
        print(
            json.dumps(
                {
                    "idx": idx + 1,
                    "total": len(records),
                    "sequence": item["sequence"],
                    "frame": item["frame"],
                    "status": item["status"],
                    "valid_particles": item["valid_particles"],
                    "duplicate_particles": item["duplicate_particles"],
                    "seconds": item["seconds"],
                },
                sort_keys=True,
            ),
            flush=True,
        )

    valid = [item for item in report if item["valid"]]
    summary = {
        "trajectory_dir": str(root),
        "sanitize_mode": "particle_resample",
        "radius": float(radius),
        "radius_tag": format_sanitize_radius(radius),
        "min_valid_particles": int(min_valid_particles),
        "total": len(report),
        "valid": len(valid),
        "invalid": len(report) - len(valid),
        "dry_run": bool(dry_run),
        "records": report,
    }
    output_path = Path(output) if output else root / f"trajectory_sanitize_r{format_sanitize_radius(radius)}.json"
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output_path),
                "total": summary["total"],
                "valid": summary["valid"],
                "invalid": summary["invalid"],
                "radius": summary["radius"],
                "min_valid_particles": summary["min_valid_particles"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
