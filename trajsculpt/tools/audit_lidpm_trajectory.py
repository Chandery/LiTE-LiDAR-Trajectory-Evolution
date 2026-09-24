from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np

from trajsculpt.data.trajectories import load_trajectory_manifest


OFFICIAL_TIMESTEPS = np.asarray(
    [299, 284, 269, 254, 239, 224, 209, 194, 179, 164, 150, 135, 120, 105, 90, 75, 60, 45, 30, 15],
    dtype=np.int64,
)


@click.command()
@click.option("--trajectory-dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--frames-per-sequence", default=100, type=int, show_default=True)
def main(trajectory_dir: str, frames_per_sequence: int) -> None:
    root = Path(trajectory_dir)
    records = load_trajectory_manifest(root)
    expected = {
        ("%02d" % sequence, "%06d" % frame)
        for sequence in range(11)
        for frame in range(int(frames_per_sequence))
    }
    if set(records) != expected:
        missing = sorted(expected.difference(records))[:10]
        extra = sorted(set(records).difference(expected))[:10]
        raise ValueError("LiDPM manifest coverage mismatch: missing=%s extra=%s" % (missing, extra))

    required = {"x_init", "states", "timesteps", "condition", "final_raw", "final_post"}
    for index, (key, record) in enumerate(sorted(records.items()), start=1):
        if record.get("teacher_name") != "lidpm" or int(record.get("format_version", 0)) != 2:
            raise ValueError("Invalid LiDPM manifest contract for %s" % (key,))
        path = Path(record["trajectory_path"])
        with np.load(path) as data:
            missing_keys = required.difference(data.files)
            if missing_keys:
                raise ValueError("%s is missing keys %s" % (path, sorted(missing_keys)))
            if tuple(data["states"].shape) != (21, 180000, 3):
                raise ValueError("Invalid states shape in %s: %s" % (path, data["states"].shape))
            if tuple(data["condition"].shape) != (18000, 3):
                raise ValueError("Invalid condition shape in %s: %s" % (path, data["condition"].shape))
            if not np.array_equal(data["timesteps"], OFFICIAL_TIMESTEPS):
                raise ValueError("Invalid official timestep vector in %s" % path)
            if not np.isfinite(data["condition"]).all():
                raise ValueError("Non-finite condition in %s" % path)
        if index % 100 == 0:
            print("LiDPM audit: %d/%d" % (index, len(records)), flush=True)

    result = {
        "trajectory_dir": str(root.resolve()),
        "records": len(records),
        "sequences": list(range(11)),
        "frames_per_sequence": int(frames_per_sequence),
        "states_shape": [21, 180000, 3],
        "condition_shape": [18000, 3],
        "timesteps": OFFICIAL_TIMESTEPS.tolist(),
        "valid": True,
    }
    output = root / "lidpm_cache_audit.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print("LIDPM_CACHE_AUDIT_PASSED records=%d output=%s" % (len(records), output))


if __name__ == "__main__":
    main()
