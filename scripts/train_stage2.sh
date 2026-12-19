#!/usr/bin/env bash
set -euo pipefail

# Stage 2: fine-tune the final stage-1 checkpoint for 5 epochs with the
# terminal structural losses. This stage produces the released checkpoint.
# Usage: scripts/train_stage2.sh runs/lite_stage1/<run>/checkpoints/last.ckpt
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <stage-1 checkpoint> [extra run.py train options]" >&2
  exit 2
fi
STAGE1_CKPT="$1"
shift
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="$ROOT_DIR/configs/lite_stage2.yaml"
cd "$ROOT_DIR"
python run.py check config --config "$CONFIG_PATH"
exec python run.py train --config "$CONFIG_PATH" --initialize "$STAGE1_CKPT" "$@"
