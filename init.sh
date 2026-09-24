#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-quick}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
TASK_CACHE_ROOT="${TRAJSCULPT_VERIFY_CACHE:-/tmp/trajsculpt-verify}"

cd "$ROOT_DIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$TASK_CACHE_ROOT/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$TASK_CACHE_ROOT/cache}"
export PYKEOPS_CACHE_FOLDER="${PYKEOPS_CACHE_FOLDER:-$TASK_CACHE_ROOT/keops}"
export KEOPS_CACHE_FOLDER="${KEOPS_CACHE_FOLDER:-$TASK_CACHE_ROOT/keops}"
export KEOPS_CACHE_DIR="${KEOPS_CACHE_DIR:-$TASK_CACHE_ROOT/keops}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$PYKEOPS_CACHE_FOLDER"

syntax_check() {
  "$PYTHON_BIN" - <<'PY'
import ast
from pathlib import Path

for root in (Path("trajsculpt"), Path("tests"), Path("scripts")):
    for path in sorted(root.rglob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
print("Python syntax check passed")
PY
}

config_check() {
  "$PYTHON_BIN" run.py check config --config configs/ctm_radius_attn_random_hybrid_dsm_reentry.yaml
  "$PYTHON_BIN" run.py check config --config configs/smoke.yaml
}

full_import_check() {
  "$PYTHON_BIN" - <<'PY'
import importlib

modules = [
    "trajsculpt.config",
    "trajsculpt.data.samplers",
    "trajsculpt.data.trajectories",
    "trajsculpt.models.sparse_ctm",
    "trajsculpt.training.objectives",
    "trajsculpt.training.module",
    "trajsculpt.training.runner",
    "trajsculpt.runtime.metrics",
    "trajsculpt.runtime.rollout",
    "trajsculpt.tools.precompute_trajectory",
    "trajsculpt.tools.evaluate",
    "trajsculpt.cli",
]
for name in modules:
    importlib.import_module(name)
    print("Import passed:", name)
PY
}

data_check() {
  "$PYTHON_BIN" run.py check data --config configs/smoke.yaml
  "$PYTHON_BIN" - <<'PY'
from trajsculpt.config import load_config
from trajsculpt.data.trajectories import load_trajectory_manifest

config = load_config("configs/smoke.yaml")
records = load_trajectory_manifest(config.path(config.data.trajectory_dir, under_artifacts=True))
assert records, "Smoke trajectory manifest is empty"
print("Smoke trajectory manifest records:", len(records))
PY
}

case "$MODE" in
  quick)
    syntax_check
    config_check
    ;;
  full)
    syntax_check
    config_check
    full_import_check
    ;;
  data)
    syntax_check
    config_check
    data_check
    ;;
  *)
    echo "Usage: ./init.sh [quick|full|data]" >&2
    exit 2
    ;;
esac
