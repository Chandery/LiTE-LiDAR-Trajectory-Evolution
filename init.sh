#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-quick}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
TASK_CACHE_ROOT="${LITE_VERIFY_CACHE:-/tmp/lite-verify}"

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

for root in (Path("lite"), Path("scripts")):
    if not root.exists():
        continue
    for path in sorted(root.rglob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
print("Python syntax check passed")
PY
}

config_check() {
  "$PYTHON_BIN" run.py check config --config configs/lite_stage1.yaml
  "$PYTHON_BIN" run.py check config --config configs/lite_stage2.yaml
}

full_import_check() {
  "$PYTHON_BIN" - <<'PY'
import importlib

modules = [
    "lite.config",
    "lite.data.samplers",
    "lite.data.trajectories",
    "lite.models.sparse_ctm",
    "lite.training.objectives",
    "lite.training.module",
    "lite.training.runner",
    "lite.runtime.metrics",
    "lite.runtime.rollout",
    "lite.tools.precompute_trajectory",
    "lite.tools.evaluate",
    "lite.cli",
]
for name in modules:
    importlib.import_module(name)
    print("Import passed:", name)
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
  *)
    echo "Usage: ./init.sh [quick|full]" >&2
    exit 2
    ;;
esac
