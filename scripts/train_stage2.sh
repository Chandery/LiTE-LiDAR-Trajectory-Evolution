#!/usr/bin/env bash
set -euo pipefail

# Fine-tune a checkpoint produced by scripts/train.sh for 5 epochs with the
# terminal structural losses.
# Usage: scripts/train_stage2.sh runs/lite/<run>/checkpoints/last.ckpt [extra run.py train options]
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <checkpoint> [extra run.py train options]" >&2
  exit 2
fi
INIT_CKPT="$1"
shift
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="$ROOT_DIR/configs/lite.yaml"
OVERRIDES=(
  --set experiment=lite_stage2
  --set data.geometry_sidecar_required=true
  --set loss.direct_gt_scale_override=1.0
  --set loss.teacher_fidelity_epochs=0
  --set loss.gt_refine_ramp_epochs=1
  --set loss.voxel_dice_weight=0.04288917464571472
  --set loss.density_collision_weight=0.05939402869366157
  --set loss.keypoint_coverage_weight=0.007598249188293653
  --set loss.corner_angle_weight=0.0011757530335818848
  --set trainer.max_epochs=5
  --set trainer.learning_rate=3.0e-05
  --set trainer.lr_schedule=none
  --set trainer.validation_interval_batches=125
)
cd "$ROOT_DIR"
python run.py check config --config "$CONFIG_PATH" "${OVERRIDES[@]}"
exec python run.py train --config "$CONFIG_PATH" "${OVERRIDES[@]}" --initialize "$INIT_CKPT" "$@"
