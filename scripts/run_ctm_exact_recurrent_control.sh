#!/usr/bin/env bash
set -euo pipefail

# Train the paper model. Edit paths in the YAML for your environment.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="$ROOT_DIR/configs/ctm_exact_recurrent_control_t3.yaml"
cd "$ROOT_DIR"
python run.py check config --config "$CONFIG_PATH"
exec python run.py train --config "$CONFIG_PATH"
