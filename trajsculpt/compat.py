"""Runtime boundary for the sibling LiDiff checkout."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def ensure_lidiff_on_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    candidates = []
    if os.environ.get("LIDIFF_ROOT"):
        candidates.append(Path(os.environ["LIDIFF_ROOT"]).expanduser())
    candidates.append(root.parent / "LiDiff")
    for candidate in candidates:
        if (candidate / "lidiff").is_dir():
            value = str(candidate.resolve())
            if value not in sys.path:
                sys.path.insert(0, value)
            return candidate.resolve()
    raise RuntimeError("LiDiff was not found. Set LIDIFF_ROOT or keep LiDiff next to TrajSculpt.")


def ensure_lidpm_on_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    candidates = []
    if os.environ.get("LIDPM_ROOT"):
        candidates.append(Path(os.environ["LIDPM_ROOT"]).expanduser())
    candidates.append(root.parent / "LiDPM")
    for candidate in candidates:
        if (candidate / "lidpm").is_dir():
            value = str(candidate.resolve())
            if value not in sys.path:
                sys.path.insert(0, value)
            return candidate.resolve()
    raise RuntimeError("LiDPM was not found. Set LIDPM_ROOT or keep LiDPM next to TrajSculpt.")
