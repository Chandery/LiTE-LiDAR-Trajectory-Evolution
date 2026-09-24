from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch


GEOMETRY_SCHEMA_VERSION = 1
GEOMETRY_KEYS = (
    "keypoints",
    "saliency",
    "keypoint_scale",
    "edge_index",
    "edge_length",
    "edge_kind",
    "edge_valid",
    "angle_index",
    "angle_cosine",
    "angle_valid",
)


def geometry_sidecar_path(root: str | Path, sequence: str, frame: str) -> Path:
    return Path(root) / ("seq_%s" % str(sequence).zfill(2)) / ("%s_geometry.npz" % frame)


def cloud_signature(points: np.ndarray) -> tuple[int, np.ndarray, float]:
    value = np.asarray(points, dtype=np.float32)
    return int(value.shape[0]), value.astype(np.float64).sum(axis=0), float(np.square(value.astype(np.float64)).sum())


def load_geometry_sidecar(
    path: str | Path,
    source_points: torch.Tensor | np.ndarray | None = None,
) -> Dict[str, torch.Tensor]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Missing geometry sidecar: %s" % path)
    with np.load(path) as data:
        version = int(np.asarray(data["schema_version"]).item())
        if version != GEOMETRY_SCHEMA_VERSION:
            raise ValueError(
                "Geometry sidecar schema mismatch for %s: found %d expected %d"
                % (path, version, GEOMETRY_SCHEMA_VERSION)
            )
        missing = [key for key in GEOMETRY_KEYS if key not in data]
        if missing:
            raise ValueError("Geometry sidecar %s is missing keys: %s" % (path, missing))
        if source_points is not None:
            value = source_points.detach().cpu().numpy() if torch.is_tensor(source_points) else source_points
            count, coordinate_sum, square_sum = cloud_signature(value)
            if count != int(np.asarray(data["source_point_count"]).item()):
                raise ValueError("Geometry sidecar source point count mismatch: %s" % path)
            if not np.allclose(coordinate_sum, data["source_coordinate_sum"], rtol=1e-7, atol=1e-4):
                raise ValueError("Geometry sidecar source coordinate checksum mismatch: %s" % path)
            if not np.isclose(square_sum, float(data["source_square_sum"]), rtol=1e-7, atol=1e-3):
                raise ValueError("Geometry sidecar source square checksum mismatch: %s" % path)
        return {
            "keypoints": torch.from_numpy(np.asarray(data["keypoints"], dtype=np.float32)),
            "saliency": torch.from_numpy(np.asarray(data["saliency"], dtype=np.float32)),
            "keypoint_scale": torch.from_numpy(np.asarray(data["keypoint_scale"], dtype=np.int64)),
            "edge_index": torch.from_numpy(np.asarray(data["edge_index"], dtype=np.int64)),
            "edge_length": torch.from_numpy(np.asarray(data["edge_length"], dtype=np.float32)),
            "edge_kind": torch.from_numpy(np.asarray(data["edge_kind"], dtype=np.int64)),
            "edge_valid": torch.from_numpy(np.asarray(data["edge_valid"], dtype=np.bool_)),
            "angle_index": torch.from_numpy(np.asarray(data["angle_index"], dtype=np.int64)),
            "angle_cosine": torch.from_numpy(np.asarray(data["angle_cosine"], dtype=np.float32)),
            "angle_valid": torch.from_numpy(np.asarray(data["angle_valid"], dtype=np.bool_)),
        }
