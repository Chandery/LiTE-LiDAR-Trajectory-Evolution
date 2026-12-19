#!/usr/bin/env bash
set -euo pipefail

# Stage 1: train LiTE from random initialization for 20 epochs.
# Edit the paths in configs/lite_stage1.yaml for your environment first.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="$ROOT_DIR/configs/lite_stage1.yaml"
cd "$ROOT_DIR"
python run.py check config --config "$CONFIG_PATH"
exec python run.py train --config "$CONFIG_PATH" "$@"
