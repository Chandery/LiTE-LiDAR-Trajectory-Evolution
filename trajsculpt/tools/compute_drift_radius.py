from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np

from trajsculpt.data.trajectories import load_ctm_states_and_timesteps, load_trajectory_manifest


def parse_gaps(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


@click.command()
@click.option("--trajectory-dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--sanitize-radius", type=float, default=None)
@click.option("--require-sanitized/--no-require-sanitized", default=True)
@click.option("--gaps", default="1,5,13,25,50")
@click.option("--quantile", default=0.95, type=float)
@click.option("--margin", default=0.5, type=float)
@click.option("--max-records", type=int, default=None)
@click.option("--output", required=True, type=click.Path(dir_okay=False))
def main(
    trajectory_dir: str,
    sanitize_radius: float | None,
    require_sanitized: bool,
    gaps: str,
    quantile: float,
    margin: float,
    max_records: int | None,
    output: str,
) -> None:
    records = list(load_trajectory_manifest(trajectory_dir).values())
    if max_records is not None:
        records = records[: max(0, max_records)]
    gap_values = parse_gaps(gaps)
    output_payload = {
        "trajectory_dir": str(trajectory_dir),
        "sanitize_radius": sanitize_radius,
        "quantile": float(quantile),
        "margin": float(margin),
        "record_count": len(records),
        "gaps": {},
    }
    for gap in gap_values:
        drift_values = []
        for record in records:
            states, _ = load_ctm_states_and_timesteps(
                record["trajectory_path"],
                use_state_mmap=True,
                sanitize_radius=sanitize_radius,
                require_sanitized=require_sanitized,
            )
            if gap >= states.shape[0]:
                continue
            base = np.asarray(states[0], dtype=np.float32)
            target = np.asarray(states[gap], dtype=np.float32)
            drift_values.append(np.linalg.norm(target - base, axis=1).astype(np.float32))
        if not drift_values:
            continue
        drift = np.concatenate(drift_values)
        q_value = float(np.quantile(drift, quantile))
        output_payload["gaps"][str(gap)] = {
            "count": int(drift.size),
            "mean": float(drift.mean()),
            "p90": float(np.quantile(drift, 0.90)),
            "p95": float(np.quantile(drift, 0.95)),
            "p99": float(np.quantile(drift, 0.99)),
            "max": float(drift.max()),
            "radius": q_value + float(margin),
        }

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote drift radius stats: {output_path}")
    for gap, record in output_payload["gaps"].items():
        print(
            f"gap {gap}: radius={record['radius']:.4f} "
            f"p95={record['p95']:.4f} p99={record['p99']:.4f} max={record['max']:.4f}"
        )


if __name__ == "__main__":
    main()
